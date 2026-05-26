import argparse
import logging
from pyspark.sql import SparkSession, functions as F, types as T

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("CY_Validator")

parser = argparse.ArgumentParser(description="CY Extractor Validator")
parser.add_argument("--source_table", required=True)
args = parser.parse_args()
source_table = args.source_table

spark = SparkSession.builder.appName("CY_Extractor_Validator").getOrCreate()

fields = [
    "source_file", "broker_name", "broker_phone", "broker_fax", "broker_address",
    "broker_city", "broker_state", "broker_zipcode", "broker_email",
    "loadConfirmationNumber", "totalCarrierPay", "carrier_name", "carrier_mc",
    "carrier_address", "carrier_city", "carrier_state", "carrier_zipcode",
    "carrier_phone", "carrier_fax", "carrier_contact", "pickup_customer_1",
    "pickup_address_1", "pickup_city_1", "pickup_state_1", "pickup_zipcode_1",
    "pickup_start_datetime_1", "pickup_end_datetime_1", "delivery_customer_1",
    "delivery_customer_2", "delivery_address_1", "delivery_address_2",
    "delivery_city_1", "delivery_city_2", "delivery_state_1", "delivery_state_2",
    "delivery_zipcode_1", "delivery_zipcode_2", "delivery_start_datetime_1",
    "delivery_start_datetime_2", "delivery_end_datetime_1", "delivery_end_datetime_2"
]
schema = T.StructType([T.StructField(f, T.StringType()) for f in fields])

truth_record = {
    "source_file": "dbfs:/Volumes/logistics/bronze/raw/txt/source=CY/1692743115511_CY%20FL-GA-FL.txt",
    "broker_name": "Coyote Logistics, LLC",
    "broker_phone": "+1 (773) 365 6256 x6256",
    "broker_fax": "+1 (773) 365 4256",
    "broker_address": "960 Northpoint Parkway Suite 150",
    "broker_city": "Alpharetta",
    "broker_state": "GA",
    "broker_zipcode": "30005",
    "broker_email": "CarrierInvoices@coyote.com; Dan.Matkovic@coyote.com",
    "loadConfirmationNumber": "29729650",
    "totalCarrierPay": "2000.00",
    "carrier_name": "GTT Freight Corp",
    "carrier_mc": "3723304",
    "carrier_address": "",
    "carrier_city": "",
    "carrier_state": "",
    "carrier_zipcode": "",
    "carrier_phone": "None",
    "carrier_fax": "None",
    "carrier_contact": "",
    "pickup_customer_1": "Flowers Bakeris-Lakeland",
    "pickup_address_1": "3355 W MEMORIAL BLVD",
    "pickup_city_1": "Lakeland",
    "pickup_state_1": "FL",
    "pickup_zipcode_1": "33815",
    "pickup_start_datetime_1": "2023-08-23T14:00:00",
    "pickup_end_datetime_1": "2023-08-23T14:00:00",
    "delivery_customer_1": "FLOWERS BAKING CO OF VILLA RICA LLC",
    "delivery_customer_2": "Flowers Bakeris-Lakeland",
    "delivery_address_1": "134 DOYLE MCCLAIN DR",
    "delivery_address_2": "3355 W MEMORIAL BLVD",
    "delivery_city_1": "Villa Rica",
    "delivery_city_2": "Lakeland",
    "delivery_state_1": "GA",
    "delivery_state_2": "FL",
    "delivery_zipcode_1": "30180",
    "delivery_zipcode_2": "33815",
    "delivery_start_datetime_1": "2023-08-23T22:00:00",
    "delivery_start_datetime_2": "2023-08-24T15:00:00",
    "delivery_end_datetime_1": "2023-08-24T02:00:00",
    "delivery_end_datetime_2": "2023-08-25T02:00:00",
}
truth_df = spark.createDataFrame([truth_record], schema=schema)
target_df = spark.table(source_table)

def normalize(df):
    string_cols = [c for c, t in df.dtypes if t == "string"]
    return df.select(*[
        F.trim(F.lower(F.coalesce(F.col(c), F.lit("")))).alias(c) if c in string_cols else F.col(c)
        for c in df.columns
    ])

truth_df = normalize(truth_df)
target_df = normalize(target_df)

load_id = truth_record["loadConfirmationNumber"]
target_rows = target_df.filter(F.col("loadConfirmationNumber") == load_id).collect()
results = []

if not target_rows:
    logger.error(f"No record found for loadConfirmationNumber={load_id}")
    for c in schema.fieldNames():
        results.append((c, "❌ Missing record", truth_record.get(c), None))
else:
    logger.info(f"Found record for loadConfirmationNumber={load_id}")
    target_values = target_rows[0].asDict()
    for c in schema.fieldNames():
        truth_val = truth_record.get(c) or ""
        target_val = target_values.get(c) or ""
        norm_truth = str(truth_val).strip().lower()
        norm_target = str(target_val).strip().lower()
        status = "✅ Match" if norm_truth == norm_target else "❌ Mismatch"
        results.append((c, status, truth_val, target_val))

logger.info(f"Validation results for loadConfirmationNumber={load_id}:")
for field, status, truth, target in results:
    if status == "✅ Match":
        logger.info(f"{field:30} | {status:10} | truth='{truth}' | target='{target}'")
    else:
        logger.error(f"{field:30} | {status:10} | truth='{truth}' | target='{target}'")

errors = [r for r in results if r[1].startswith("❌")]
if errors:
    logger.error(f"Validation failed for {len(errors)} fields")
    for field, _, truth, target in errors:
        logger.error(f"  - {field}: expected='{truth}' got='{target}'")
    raise ValueError(f"Validation failed for {len(errors)} fields")
else:
    logger.info("✅ All fields match perfectly.")
