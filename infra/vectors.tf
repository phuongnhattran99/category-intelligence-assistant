# Vector store for text retrieval (week2-plan §5.2).
#
# Every index setting is fixed at creation: data type, dimension, distance
# metric, and the list of non-filterable metadata keys. Changing any of them
# makes Terraform destroy the index and create a new, empty one. That is
# acceptable only because the raw vectors are kept on disk (data/interim), so
# reloading costs PutVectors calls and no Bedrock calls. The -v1 suffix lets a
# successor index exist beside this one while it is being filled.
#
# force_destroy stays off: `terraform destroy` fails while the bucket still
# holds vectors, which is the point.

resource "aws_s3vectors_vector_bucket" "main" {
  vector_bucket_name = "${local.prefix}-vectors-${data.aws_caller_identity.current.account_id}"
}

# chunk_text alone can approach the 2 KB limit on filterable metadata per
# vector, and neither key is ever used as a filter: both exist to display a
# citation. Every other metadata key stays filterable without being declared.
# ingest/load_vectors.py holds the same list, and a test keeps the two equal.
resource "aws_s3vectors_index" "filings" {
  vector_bucket_name = aws_s3vectors_vector_bucket.main.vector_bucket_name
  index_name         = "filings-v1"
  data_type          = "float32"
  dimension          = 1536
  distance_metric    = "cosine"

  metadata_configuration {
    non_filterable_metadata_keys = ["chunk_text", "source_url"]
  }
}

output "vector_bucket_name" {
  value = aws_s3vectors_vector_bucket.main.vector_bucket_name
}

output "filings_index_name" {
  value = aws_s3vectors_index.filings.index_name
}
