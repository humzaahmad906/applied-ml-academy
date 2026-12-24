# Lesson 9.40: one model on Cloud Run and on GKE Autopilot. Never applied yet.
# "image" is empty in the first apply, because the registry must exist before the image.

terraform {
  required_version = ">= 1.11"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 8.12" }
    random = { source = "hashicorp/random", version = "~> 3.7" }
  }
}

variable "project" { type = string }
variable "billing_account" { type = string }
variable "caller" {
  type        = string
  description = "Who may call the Cloud Run service, for example user:you@example.com"
}
variable "github_repository_id" {
  type        = string
  description = "The number of your repository, not its name"
}
variable "region" {
  type    = string
  default = "us-central1"
}
variable "image" {
  type    = string
  default = ""
}
variable "restart" {
  type        = string
  default     = "0"
  description = "Any new value makes Cloud Run replace its instances"
}

provider "google" {
  project = var.project
  region  = var.region
  # The budget API needs these two when a person, not a service account, is logged in.
  billing_project       = var.project
  user_project_override = true
}

data "google_project" "this" {}

# A deleted identity pool keeps its name for 30 days. A new suffix allows a rebuild today.
resource "random_id" "suffix" { byte_length = 3 }

locals {
  suffix   = random_id.suffix.hex
  services = ["artifactregistry", "billingbudgets", "compute", "container", "iam", "iamcredentials", "run", "storage", "sts"]
  pools    = "iam.googleapis.com/projects/${data.google_project.this.number}/locations/global/workloadIdentityPools"
}

resource "google_project_service" "api" {
  for_each           = toset(local.services)
  service            = "${each.key}.googleapis.com"
  disable_on_destroy = false
}

# --- Money ---

resource "google_billing_budget" "lab" {
  billing_account = var.billing_account
  display_name    = "ama-final-${local.suffix}"
  budget_filter {
    projects               = ["projects/${data.google_project.this.number}"]
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }
  amount {
    specified_amount {
      currency_code = "USD" # must be the currency of your billing account
      units         = "20"
    }
  }
  threshold_rules { threshold_percent = 0.25 }
  threshold_rules { threshold_percent = 1.0 }
  depends_on = [google_project_service.api]
}

# --- Storage and images ---

resource "google_storage_bucket" "models" {
  name                        = "${var.project}-models-${local.suffix}"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # a lab. In production, leave this out.
  soft_delete_policy { retention_duration_seconds = 0 }
  depends_on = [google_project_service.api]
}

# Somebody else's data. The service must not be able to read it.
resource "google_storage_bucket" "other" {
  name                        = "${var.project}-other-${local.suffix}"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true
  soft_delete_policy { retention_duration_seconds = 0 }
  depends_on = [google_project_service.api]
}

resource "google_storage_bucket_object" "other" {
  bucket  = google_storage_bucket.other.name
  name    = "not-for-the-model.txt"
  content = "toy data"
}

resource "google_artifact_registry_repository" "images" {
  repository_id = "ama-final"
  location      = var.region
  format        = "DOCKER"
  depends_on    = [google_project_service.api]
}

# --- Keyless login for CI: one repository, one branch, one right ---

resource "google_iam_workload_identity_pool" "ci" {
  workload_identity_pool_id = "ci-${local.suffix}"
  depends_on                = [google_project_service.api]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.ci.workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  attribute_mapping = {
    "google.subject"          = "assertion.sub"
    "attribute.repository_id" = "assertion.repository_id"
  }
  attribute_condition = "assertion.repository_id == '${var.github_repository_id}' && assertion.ref == 'refs/heads/main'"
  oidc { issuer_uri = "https://token.actions.githubusercontent.com" }
}

resource "google_artifact_registry_repository_iam_member" "ci_push" {
  location   = var.region
  repository = google_artifact_registry_repository.images.name
  role       = "roles/artifactregistry.writer"
  member     = "principalSet://${local.pools}/${google_iam_workload_identity_pool.ci.workload_identity_pool_id}/attribute.repository_id/${var.github_repository_id}"
}

# --- Way one: Cloud Run ---

resource "google_service_account" "run" {
  account_id = "ama-final-run"
  depends_on = [google_project_service.api]
}

resource "google_storage_bucket_iam_member" "run_reads_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.run.member
}

resource "google_cloud_run_v2_service" "model" {
  count               = var.image == "" ? 0 : 1
  name                = "ama-final"
  location            = var.region
  deletion_protection = false

  template {
    service_account                  = google_service_account.run.email
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2"
    max_instance_request_concurrency = 10
    scaling {
      min_instance_count = 0
      max_instance_count = 6
    }
    containers {
      image = var.image
      ports { container_port = 8080 }
      env {
        name  = "MODEL_PATH"
        value = "/model/v1/model.json"
      }
      env {
        name  = "WORK_MS"
        value = "50"
      }
      env {
        name  = "RESTART"
        value = var.restart
      }
      resources {
        limits   = { cpu = "1", memory = "512Mi" }
        cpu_idle = true # pay only while a request is handled
      }
      startup_probe {
        http_get { path = "/ready" }
        period_seconds    = 2
        failure_threshold = 30
      }
      volume_mounts {
        name       = "models"
        mount_path = "/model"
      }
    }
    volumes {
      name = "models"
      gcs {
        bucket    = google_storage_bucket.models.name
        read_only = true
      }
    }
  }
  depends_on = [google_storage_bucket_iam_member.run_reads_models]
}

resource "google_cloud_run_v2_service_iam_member" "caller" {
  count    = var.image == "" ? 0 : 1
  name     = google_cloud_run_v2_service.model[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = var.caller
}

# The same identity as the service, used once to test what it can read.
resource "google_cloud_run_v2_job" "probe" {
  count               = var.image == "" ? 0 : 1
  name                = "ama-final-probe"
  location            = var.region
  deletion_protection = false
  template {
    template {
      service_account = google_service_account.run.email
      max_retries     = 0
      containers {
        image   = var.image
        command = ["python"]
        args = [
          "-c", file("${path.module}/probe.py"),
          "${google_storage_bucket.models.name}/v1/model.json",
          "${google_storage_bucket.other.name}/${google_storage_bucket_object.other.name}",
        ]
      }
    }
  }
  depends_on = [google_storage_bucket_iam_member.run_reads_models]
}

# --- Way two: GKE Autopilot ---

resource "google_compute_network" "lab" {
  name                    = "ama-final"
  auto_create_subnetworks = true
  depends_on              = [google_project_service.api]
}

resource "google_service_account" "nodes" {
  account_id = "ama-final-nodes"
  depends_on = [google_project_service.api]
}

resource "google_project_iam_member" "nodes" {
  project = var.project
  role    = "roles/container.defaultNodeServiceAccount"
  member  = google_service_account.nodes.member
}

resource "google_artifact_registry_repository_iam_member" "nodes_pull" {
  location   = var.region
  repository = google_artifact_registry_repository.images.name
  role       = "roles/artifactregistry.reader"
  member     = google_service_account.nodes.member
}

resource "google_container_cluster" "lab" {
  name                = "ama-final"
  location            = var.region
  network             = google_compute_network.lab.name
  enable_autopilot    = true
  deletion_protection = false
  cluster_autoscaling {
    auto_provisioning_defaults {
      service_account = google_service_account.nodes.email
      oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    }
  }
  depends_on = [google_project_iam_member.nodes]
}

# The pods' own identity: service account "model" in namespace "model".
resource "google_storage_bucket_iam_member" "pods_read_models" {
  bucket     = google_storage_bucket.models.name
  role       = "roles/storage.objectViewer"
  member     = "principal://${local.pools}/${var.project}.svc.id.goog/subject/ns/model/sa/model"
  depends_on = [google_container_cluster.lab] # the pool appears with the first cluster
}

output "repository" { value = "${var.region}-docker.pkg.dev/${var.project}/${google_artifact_registry_repository.images.name}" }
output "models" { value = google_storage_bucket.models.name }
output "other" { value = "${google_storage_bucket.other.name}/${google_storage_bucket_object.other.name}" }
output "url" { value = one(google_cloud_run_v2_service.model[*].uri) }
output "ci_provider" { value = google_iam_workload_identity_pool_provider.github.name }
output "region" { value = var.region }
output "project" { value = var.project }
