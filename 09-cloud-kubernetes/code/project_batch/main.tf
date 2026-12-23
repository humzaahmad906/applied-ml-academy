# Project 9.16 on AWS. Not applied yet, and not checked with "terraform validate".
# It was written from the documentation of provider version 6.75.
#
#   terraform init
#   terraform plan -out=batch.tfplan -var "image=<repository>@sha256:<digest>"
#   terraform apply batch.tfplan

terraform {
  required_version = ">= 1.11"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image" {
  type        = string
  description = "Full name of the worker image, with its digest"
  validation {
    condition     = strcontains(var.image, "@sha256:")
    error_message = "Name the image by its digest. A tag can move."
  }
}

variable "architecture" {
  type        = string
  description = "X86_64, or ARM64 if you built the image on an Arm computer"
  default     = "X86_64"
}

variable "max_workers" {
  type    = number
  default = 2
}

variable "visibility" {
  type        = number
  description = "Seconds a message stays hidden. More than twice the slowest file."
  default     = 300
}

variable "stop_seconds" {
  type        = number
  description = "Time between SIGTERM and SIGKILL. Fargate allows at most 120."
  default     = 60
}

variable "slow_seconds" {
  type        = number
  description = "Only for the kill test: wait this long before each write"
  default     = 0
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "batch-lab" }
  }
}

data "aws_caller_identity" "me" {}

data "aws_availability_zones" "here" {
  state = "available"
}

locals {
  account    = data.aws_caller_identity.me.account_id
  repository = split("/", split("@", var.image)[0])[1]
}

# ---------- Files ----------

resource "aws_s3_bucket" "files" {
  bucket        = "batch-lab-${local.account}"
  force_destroy = true # a lab bucket: destroy may delete the files in it
}

# ---------- Queue and dead-letter queue ----------

resource "aws_sqs_queue" "dead" {
  name                      = "batch-dead"
  message_retention_seconds = 1209600 # 14 days, the most that SQS allows
}

resource "aws_sqs_queue" "work" {
  name                       = "batch-work"
  visibility_timeout_seconds = var.visibility
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.dead.arn
    maxReceiveCount     = 3
  })
}

resource "aws_sqs_queue_policy" "bucket_may_send" {
  queue_url = aws_sqs_queue.work.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "s3.amazonaws.com" }
      Action    = "sqs:SendMessage"
      Resource  = aws_sqs_queue.work.arn
      Condition = {
        ArnLike      = { "aws:SourceArn" = aws_s3_bucket.files.arn }
        StringEquals = { "aws:SourceAccount" = local.account }
      }
    }]
  })
}

resource "aws_s3_bucket_notification" "new_input" {
  bucket = aws_s3_bucket.files.id
  queue {
    queue_arn     = aws_sqs_queue.work.arn
    events        = ["s3:ObjectCreated:*"]
    filter_prefix = "in/" # never the prefix that the worker writes to
  }
  depends_on = [aws_sqs_queue_policy.bucket_may_send]
}

# ---------- A network without a way to the internet ----------

resource "aws_vpc" "private" {
  cidr_block           = "10.0.0.0/24"
  enable_dns_support   = true
  enable_dns_hostnames = true # private DNS of the endpoints needs both
}

resource "aws_subnet" "workers" {
  vpc_id            = aws_vpc.private.id
  cidr_block        = "10.0.0.0/26"
  availability_zone = data.aws_availability_zones.here.names[0]
}

resource "aws_route_table" "workers" {
  vpc_id = aws_vpc.private.id # no route to an internet gateway, no NAT
}

resource "aws_route_table_association" "workers" {
  subnet_id      = aws_subnet.workers.id
  route_table_id = aws_route_table.workers.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.private.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway" # no charge
  route_table_ids   = [aws_route_table.workers.id]
}

resource "aws_vpc_endpoint" "service" {
  for_each            = toset(["ecr.api", "ecr.dkr", "logs", "sqs"])
  vpc_id              = aws_vpc.private.id
  service_name        = "com.amazonaws.${var.region}.${each.key}"
  vpc_endpoint_type   = "Interface" # each one bills per hour
  subnet_ids          = [aws_subnet.workers.id]
  security_group_ids  = [aws_security_group.endpoints.id]
  private_dns_enabled = true
}

resource "aws_security_group" "workers" {
  name        = "batch-workers"
  description = "HTTPS to the endpoints and to S3, nothing in"
  vpc_id      = aws_vpc.private.id
}

resource "aws_security_group" "endpoints" {
  name        = "batch-endpoints"
  description = "HTTPS from the workers"
  vpc_id      = aws_vpc.private.id
}

resource "aws_vpc_security_group_egress_rule" "to_endpoints" {
  security_group_id            = aws_security_group.workers.id
  referenced_security_group_id = aws_security_group.endpoints.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}

resource "aws_vpc_security_group_egress_rule" "to_s3" {
  security_group_id = aws_security_group.workers.id
  prefix_list_id    = aws_vpc_endpoint.s3.prefix_list_id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}

resource "aws_vpc_security_group_ingress_rule" "from_workers" {
  security_group_id            = aws_security_group.endpoints.id
  referenced_security_group_id = aws_security_group.workers.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}

# ---------- Two roles: one starts the container, one is the worker ----------

locals {
  trust = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = { StringEquals = { "aws:SourceAccount" = local.account } }
    }]
  })
}

resource "aws_iam_role" "starter" {
  name               = "batch-starter"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "starter" {
  name = "pull-and-log"
  role = aws_iam_role.starter.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*" # this action knows no smaller resource
      },
      {
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
        ]
        Resource = "arn:aws:ecr:${var.region}:${local.account}:repository/${local.repository}"
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.worker.arn}:*"
      },
    ]
  })
}

resource "aws_iam_role" "worker" {
  name               = "batch-worker"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "worker" {
  name = "one-queue-three-prefixes"
  role = aws_iam_role.worker.id
  policy = templatefile("${path.module}/worker_policy.json.tftpl", {
    bucket_arn = aws_s3_bucket.files.arn
    queue_arn  = aws_sqs_queue.work.arn
  })
}

# ---------- Workers ----------

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/batch-lab/worker"
  retention_in_days = 7
}

resource "aws_ecs_cluster" "batch" {
  name = "batch-lab"
}

resource "aws_ecs_task_definition" "worker" {
  family                   = "batch-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.starter.arn
  task_role_arn            = aws_iam_role.worker.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = var.architecture
  }

  container_definitions = jsonencode([{
    name        = "worker"
    image       = var.image
    essential   = true
    stopTimeout = var.stop_seconds
    environment = [
      { name = "BUCKET", value = aws_s3_bucket.files.bucket },
      { name = "QUEUE_URL", value = aws_sqs_queue.work.url },
      { name = "AWS_DEFAULT_REGION", value = var.region }, # boto3 does not read AWS_REGION
      { name = "SLOW_SECONDS", value = tostring(var.slow_seconds) },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.worker.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "worker"
      }
    }
  }])
}

resource "aws_ecs_service" "worker" {
  name            = "worker"
  cluster         = aws_ecs_cluster.batch.id
  task_definition = aws_ecs_task_definition.worker.arn
  launch_type     = "FARGATE"
  desired_count   = 0

  network_configuration {
    subnets          = [aws_subnet.workers.id]
    security_groups  = [aws_security_group.workers.id]
    assign_public_ip = false
  }

  lifecycle {
    ignore_changes = [desired_count] # the scaling below owns this number
  }

  depends_on = [
    aws_iam_role_policy.starter,
    aws_iam_role_policy.worker,
    aws_vpc_endpoint.service,
    aws_vpc_endpoint.s3,
  ]
}

# ---------- From zero and back to zero ----------

resource "aws_appautoscaling_target" "worker" {
  service_namespace  = "ecs"
  resource_id        = "service/${aws_ecs_cluster.batch.name}/${aws_ecs_service.worker.name}"
  scalable_dimension = "ecs:service:DesiredCount"
  min_capacity       = 0
  max_capacity       = var.max_workers
}

resource "aws_appautoscaling_policy" "start" {
  name               = "start-workers"
  policy_type        = "StepScaling"
  service_namespace  = aws_appautoscaling_target.worker.service_namespace
  resource_id        = aws_appautoscaling_target.worker.resource_id
  scalable_dimension = aws_appautoscaling_target.worker.scalable_dimension

  step_scaling_policy_configuration {
    adjustment_type = "ExactCapacity"
    cooldown        = 60
    step_adjustment {
      metric_interval_lower_bound = 0
      scaling_adjustment          = var.max_workers
    }
  }
}

resource "aws_appautoscaling_policy" "stop" {
  name               = "stop-workers"
  policy_type        = "StepScaling"
  service_namespace  = aws_appautoscaling_target.worker.service_namespace
  resource_id        = aws_appautoscaling_target.worker.resource_id
  scalable_dimension = aws_appautoscaling_target.worker.scalable_dimension

  step_scaling_policy_configuration {
    adjustment_type = "ExactCapacity"
    cooldown        = 60
    step_adjustment {
      metric_interval_upper_bound = 0
      scaling_adjustment          = 0
    }
  }
}

resource "aws_cloudwatch_metric_alarm" "work_waits" {
  alarm_name          = "batch-work-waits"
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  dimensions          = { QueueName = aws_sqs_queue.work.name }
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_appautoscaling_policy.start.arn]
}

# Nothing waits AND nothing is being worked on, for ten minutes.
# Missing data counts as idle: in doubt, stop paying. A message that comes back starts us again.
resource "aws_cloudwatch_metric_alarm" "all_done" {
  alarm_name          = "batch-all-done"
  evaluation_periods  = 10
  threshold           = 0
  comparison_operator = "LessThanOrEqualToThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = [aws_appautoscaling_policy.stop.arn]

  metric_query {
    id          = "total"
    expression  = "waiting + hidden"
    label       = "messages waiting or hidden"
    return_data = true
  }
  metric_query {
    id = "waiting"
    metric {
      namespace   = "AWS/SQS"
      metric_name = "ApproximateNumberOfMessagesVisible"
      dimensions  = { QueueName = aws_sqs_queue.work.name }
      stat        = "Maximum"
      period      = 60
    }
  }
  metric_query {
    id = "hidden"
    metric {
      namespace   = "AWS/SQS"
      metric_name = "ApproximateNumberOfMessagesNotVisible"
      dimensions  = { QueueName = aws_sqs_queue.work.name }
      stat        = "Maximum"
      period      = 60
    }
  }
}

# Add an SNS topic to alarm_actions to get a mail. Without one, you must look.
resource "aws_cloudwatch_metric_alarm" "dead_files" {
  alarm_name          = "batch-dead-files"
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  dimensions          = { QueueName = aws_sqs_queue.dead.name }
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
}

output "bucket" {
  value = aws_s3_bucket.files.bucket
}

output "dead_queue_url" {
  value = aws_sqs_queue.dead.url
}
