import json
import logging
import boto3
import os
from datetime import datetime

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")

def lambda_handler(event, context):
    """
    AWS Lambda function that processes uploaded files from S3.
    """

    try:
        bucket_name = event["Records"][0]["s3"]["bucket"]["name"]
        file_key = event["Records"][0]["s3"]["object"]["key"]

        logger.info(f"Processing file: {file_key}")

        response = s3_client.get_object(
            Bucket=bucket_name,
            Key=file_key
        )

        file_content = response["Body"].read().decode("utf-8")

        processed_data = {
            "bucket": bucket_name,
            "file_name": file_key,
            "file_size": len(file_content),
            "processed_at": datetime.utcnow().isoformat(),
            "status": "SUCCESS"
        }

        logger.info("File processed successfully")

        return {
            "statusCode": 200,
            "body": json.dumps(processed_data)
        }

    except Exception as error:
        logger.exception("File processing failed")

        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "ERROR",
                "message": str(error)
            })
        }