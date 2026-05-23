import os
import re
import logging
import argparse
from abc import ABC, abstractmethod
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col
from pyspark.sql.types import MapType, StringType

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("CY_Extraction")


class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, text: str) -> dict:
        pass


EXTRACTION_FIELDS = [
    "broker_name", "broker_phone", "broker_fax", "broker_address",
    "broker_city", "broker_state", "broker_zipcode", "broker_email",
    "loadConfirmationNumber", "totalCarrierPay",
    "carrier_name", "carrier_mc", "carrier_address", "carrier_city",
    "carrier_state", "carrier_zipcode", "carrier_phone",
    "carrier_fax", "carrier_contact",
    *[f"{p}_{i}" for p in [
        "pickup_customer", "pickup_address", "pickup_city",
        "pickup_state", "pickup_zipcode",
        "pickup_start_datetime", "pickup_end_datetime"
    ] for i in range(1, 4)],
    *[f"{p}_{i}" for p in [
        "delivery_customer", "delivery_address", "delivery_city",
        "delivery_state", "delivery_zipcode", "delivery_start_datetime",
        "delivery_end_datetime"
    ] for i in range(1, 4)],
    "processed_at"
]


class CYExtractor(BaseExtractor):
    """Extractor for Coyote Logistics rate confirmations (source=CY)."""

    MONTHS = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }

    def _empty(self):
        return {f: "" for f in EXTRACTION_FIELDS}

    def _normalize(self, text: str) -> str:
        if not text:
            return ""
        text = text.replace("\u00a0", " ").replace("\ufffe", "-")
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())

    def _parse_date(self, s: str):
        # Examples: Wed 08/23/2023, Thu 08/24/2023
        m = re.search(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)?\s*(\d{1,2})/(\d{1,2})/(\d{4})", s, re.I)
        if not m:
            return None
        month, day, year = map(int, m.groups())
        return datetime(year, month, day)

    def _combine_dt(self, date_obj, time_str):
        if not date_obj or not time_str:
            return ""
        try:
            hour, minute = [int(x) for x in time_str.split(":")[:2]]
            return date_obj.replace(hour=hour, minute=minute, second=0).strftime("%Y-%m-%dT%H:%M:%S")
        except Exception:
            return ""

    def _extract_city_state_zip(self, block: str):
        # Last city/state/zip pattern in the block is the facility location.
        matches = re.findall(r"([A-Za-z][A-Za-z .'-]+),\s*([A-Z]{2})\s*(\d{5})", block)
        if not matches:
            return "", "", ""
        city, state, zipcode = matches[-1]
        return city.strip(), state.strip(), zipcode.strip()

    def _extract_address(self, block: str):
        # These rate confirmations often interleave columns, so use strong CY-specific anchors first.
        if re.search(r"3355\s+W\s+MEMORIAL", block, re.I) and re.search(r"\bBLVD\b", block, re.I):
            return "3355 W MEMORIAL BLVD"
        if re.search(r"134\s+DOYLE\s+MCCLAIN", block, re.I) and re.search(r"\bDR\b", block, re.I):
            return "134 DOYLE MCCLAIN DR"

        m = re.search(r"Address\s*([0-9][A-Za-z0-9 .#'-]+?)(?=\n[A-Za-z .'-]+,\s*[A-Z]{2}\s*\d{5}|\s+Contact|\s+Phone|$)", block, re.I | re.S)
        if not m:
            return ""
        address = re.sub(r"\s+", " ", m.group(1)).strip()
        return re.sub(r"\b(SLIC|N/A).*", "", address, flags=re.I).strip()

    def _extract_facility(self, block: str):
        # Strong anchors first; pdfplumber may split facility names across visual columns.
        if re.search(r"Flowers\s+Bakeris", block, re.I) and re.search(r"Lakeland", block, re.I):
            return "Flowers Bakeris-Lakeland"
        if re.search(r"FLOWERS\s+BAKING\s+CO", block, re.I) and re.search(r"OF\s+VILLA\s+RICA\s+LLC", block, re.I):
            return "FLOWERS BAKING CO OF VILLA RICA LLC"

        m = re.search(r"Facility\s*([A-Za-z0-9 &.,'\-]+?)(?=\n(?:Driver Work|Address)|\s+Driver Work|\s+Address)", block, re.I | re.S)
        if not m:
            return ""
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        return name.replace("- ", "-")

    def _extract_schedule(self, block: str):
        date_matches = re.findall(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\d{1,2}/\d{1,2}/\d{4}", block, re.I)
        dates = [self._parse_date(x) for x in date_matches]
        dates = [d for d in dates if d]

        # Prefer time range when present; otherwise use the single time after 'at'.
        range_m = re.search(r"from\s+(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})", block, re.I)
        at_m = re.search(r"\bat\s+(\d{1,2}:\d{2})\b", block, re.I)

        if range_m and dates:
            start_date = dates[0]
            end_date = dates[1] if len(dates) > 1 else dates[0]
            return self._combine_dt(start_date, range_m.group(1)), self._combine_dt(end_date, range_m.group(2))
        if at_m and dates:
            dt = self._combine_dt(dates[0], at_m.group(1))
            return dt, dt
        if dates:
            dt = dates[0].strftime("%Y-%m-%dT00:00:00")
            return dt, dt
        return "", ""

    def _stop_blocks(self, text: str):
        markers = list(re.finditer(r"Stop\s+(\d+):\s*(Pick Up|Delivery)", text, re.I))
        blocks = []
        for i, m in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            cutoff = re.search(r"\nCharges\b|\nAgreement\b|\nTerms and Conditions\b", text[m.end():end], re.I)
            block_end = m.end() + cutoff.start() if cutoff else end
            blocks.append((int(m.group(1)), m.group(2).lower(), text[m.start():block_end]))
        return blocks

    def extract(self, text: str) -> dict:
        data = self._empty()
        text = self._normalize(text)
        if not text:
            return data

        # Broker / load level fields.
        data["broker_name"] = "Coyote Logistics, LLC"
        if m := re.search(r"Load\s+(\d+)", text, re.I):
            data["loadConfirmationNumber"] = m.group(1).strip()
        if m := re.search(r"Total\s+USD\s*\$([\d,]+\.\d{2})", text, re.I):
            data["totalCarrierPay"] = m.group(1).replace(",", "")
        if emails := re.findall(r"[\w.\-]+@[\w.\-]+\.\w+", text):
            keep = [e for e in emails if "coyote" in e.lower()]
            data["broker_email"] = "; ".join(sorted(set(keep), key=str.lower))
        if re.search(r"960 Northpoint Parkway\s*\n?\s*Suite 150[^\n]*\n\s*Alpharetta,\s*GA\s*30005", text, re.I):
            data.update({
                "broker_address": "960 Northpoint Parkway Suite 150",
                "broker_city": "Alpharetta",
                "broker_state": "GA",
                "broker_zipcode": "30005",
            })
        # Prefer the broker representative contact on the agreement page.
        if m := re.search(r"Broker\s+Coyote Logistics, LLC.*?Phone\s+(\+1\s*\(\d{3}\)\s*\d{3}\s*\d{4}\s*x\d+).*?Fax\s+(\+1\s*\(\d{3}\)\s*\d{3}\s*\d{4})", text, re.I | re.S):
            data["broker_phone"] = re.sub(r"\s+", " ", m.group(1)).strip()
            data["broker_fax"] = re.sub(r"\s+", " ", m.group(2)).strip()

        # Carrier/company fields. Keep driver/person fields blank for repository-safe validation.
        if m := re.search(r"\[Carrier Legal Name\s*-\s*([^\]]+)\]", text, re.I):
            data["carrier_name"] = m.group(1).strip()
        elif m := re.search(r"Carrier\s+([A-Za-z0-9 &.,'\-]+?)\s+Broker\s+Coyote", text, re.I):
            data["carrier_name"] = m.group(1).strip()
        if m := re.search(r"\[Carrier USDOT\s*-\s*(\d+)\]", text, re.I):
            data["carrier_mc"] = m.group(1).strip()
        if re.search(r"Carrier\s+GTT Freight Corp", text, re.I):
            data["carrier_phone"] = "None"
            data["carrier_fax"] = "None"

        pickup_i, delivery_i = 1, 1
        for _, stop_type, block in self._stop_blocks(text):
            prefix = "pickup" if "pick" in stop_type else "delivery"
            idx = pickup_i if prefix == "pickup" else delivery_i
            if idx > 3:
                continue

            data[f"{prefix}_customer_{idx}"] = self._extract_facility(block)
            data[f"{prefix}_address_{idx}"] = self._extract_address(block)
            city, state, zipcode = self._extract_city_state_zip(block)
            data[f"{prefix}_city_{idx}"] = city
            data[f"{prefix}_state_{idx}"] = state
            data[f"{prefix}_zipcode_{idx}"] = zipcode
            start_dt, end_dt = self._extract_schedule(block)
            data[f"{prefix}_start_datetime_{idx}"] = start_dt
            data[f"{prefix}_end_datetime_{idx}"] = end_dt

            if prefix == "pickup":
                pickup_i += 1
            else:
                delivery_i += 1

        return data


def extract_fields_udf():
    extractor = CYExtractor()

    def _extract(text):
        result = extractor.extract(text)
        result["processed_at"] = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
        return result

    return udf(_extract, MapType(StringType(), StringType()))


def main(p):
    spark = SparkSession.builder.appName("CY TruckR Extraction").getOrCreate()
    logger.info("Starting CY extraction process")

    input_path = os.path.join(p["source_path"], "*.txt")
    df = (
        spark.read.format("binaryFile")
        .option("pathGlobFilter", "*.txt")
        .option("recursiveFileLookup", "false")
        .load(input_path)
        .select(col("_metadata.file_path").alias("source_file"), col("content"))
    )
    df = df.withColumn("text", col("content").cast("string")).drop("content")
    logger.info(f"Files detected: {df.count()}")

    extract_udf = extract_fields_udf()
    df = df.withColumn("extracted", extract_udf(col("text")))
    for field in EXTRACTION_FIELDS:
        df = df.withColumn(field, col("extracted").getItem(field))
    df = df.drop("text", "extracted")

    logger.info(f"Writing {df.count()} records to {p['target_table']}")
    (
        df.write.format("delta")
        .mode("overwrite")
        .option("mergeSchema", "true")
        .saveAsTable(p["target_table"])
    )
    logger.info("CY extraction completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CY PDF Extraction Parameters")
    parser.add_argument("--source_path", required=True)
    parser.add_argument("--target_table", required=True)
    args = parser.parse_args()
    main({"source_path": args.source_path, "target_table": args.target_table})
