import os
from pyspark.sql import SparkSession


def get_spark(name):
    """Start Spark on this machine, using all CPU cores."""
    spark = (SparkSession.builder
             .appName(name)
             .master(f"local[{os.getenv('CORES', '4')}]")
             .config("spark.driver.memory", os.getenv("DRIVER_MEMORY", "6g"))
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.local.dir", "/app/output/tmp" if os.path.isdir("/app/output") else "/tmp")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark