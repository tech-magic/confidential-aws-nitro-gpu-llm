# Copyright 2026 Wimal Perera (Bodiyabaduge Wimal Sathyajith Perera)
# Contact: wipelk41@gmail.com | wimal.perera@live.vu.edu.au
# LinkedIn: https://www.linkedin.com/in/wimalperera/
# Supported by: Institute for Sustainable Industries and Liveable Cities (ISILC), Victoria University, Melbourne, Australia
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
    tls = {
      source  = "hashicorp/tls"
      version = "~> 4.0"
    }
    local = {
      source  = "hashicorp/local"
      version = "~> 2.5"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

################################################################################
# 1. RANDOM NAMING SUFFIX & LOCALS
################################################################################

resource "random_string" "suffix" {
  length  = 4
  special = false
  upper   = false
}

data "http" "my_public_ip" {
  url = "https://checkip.amazonaws.com"
}

locals {
  poc_tag_name      = "nitro-confidential-ai"
  workload_tag_name = "gpu-enclave-host"
  naming_suffix     = random_string.suffix.result
  project_prefix    = "${local.poc_tag_name}-${local.naming_suffix}"
  home_ip_cidr      = "${chomp(data.http.my_public_ip.response_body)}/32"
  ansible_dir       = "${path.module}/../ansible"
  ssh_key_filename  = "${local.project_prefix}-host-key.pem"
}

################################################################################
# 2. AWS PROVIDER & AUTOMATIC RESOURCE TAGGING
################################################################################

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      managed_by    = "Terraform"
      poc           = local.poc_tag_name
      workload      = local.workload_tag_name
      naming_suffix = local.naming_suffix
    }
  }
}

################################################################################
# 3. AWS RESOURCE GROUP
################################################################################

resource "aws_resourcegroups_group" "enclave_resources" {
  name        = "${local.project_prefix}-rg"
  description = "Resource group tracking all Nitro Enclave GPU resources"

  resource_query {
    query = jsonencode({
      ResourceTypeFilters = ["AWS::AllSupported"]
      TagFilters = [
        {
          Key    = "poc"
          Values = [local.poc_tag_name]
        },
        {
          Key    = "workload"
          Values = [local.workload_tag_name]
        }
      ]
    })
  }
}

################################################################################
# 4. PARENT EC2 HOST SSH KEY (SEPARATE FROM BROKER/ENCLAVE KEY)
################################################################################

resource "tls_private_key" "host_ssh_key" {
  algorithm = "ED25519"
}

resource "aws_key_pair" "host_key_pair" {
  key_name   = "${local.project_prefix}-host-key"
  public_key = tls_private_key.host_ssh_key.public_key_openssh
}

resource "local_sensitive_file" "host_private_key_pem" {
  content         = tls_private_key.host_ssh_key.private_key_openssh
  filename        = "${local.ansible_dir}/${local.ssh_key_filename}"
  file_permission = "0600"
}

################################################################################
# 5. NETWORKING & EC2 INSTANCE
################################################################################

data "aws_ssm_parameter" "al2023_gpu_ami" {
  name = "/aws/service/eks/optimized-ami/1.31/amazon-linux-2023/x86_64/nvidia/recommended/image_id"
}

resource "aws_security_group" "enclave_gpu_sg" {
  name        = "${local.project_prefix}-sg"
  description = "Allow SSH from local workstation only (all broker & inference traffic tunnels over SSH)"

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [local.home_ip_cidr]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${local.project_prefix}-sg"
  }
}

resource "aws_instance" "g4dn_enclave" {
  ami                    = data.aws_ssm_parameter.al2023_gpu_ami.value
  instance_type          = "g4dn.xlarge"
  key_name               = aws_key_pair.host_key_pair.key_name
  vpc_security_group_ids = [aws_security_group.enclave_gpu_sg.id]

  enclave_options {
    enabled = true
  }

  root_block_device {
    volume_size = 100
    volume_type = "gp3"
  }

  tags = {
    Name = "${local.project_prefix}-instance"
  }
}

################################################################################
# 6. ANSIBLE FILES & SSH READINESS CHECK
################################################################################

resource "local_file" "ansible_cfg" {
  filename = "${local.ansible_dir}/ansible.cfg"
  content  = <<-EOF
    [defaults]
    inventory          = ./inventory.ini
    remote_user        = ec2-user
    private_key_file   = ./${local.ssh_key_filename}
    host_key_checking  = False
    interpreter_python = auto_silent
    log_path           = ./ansible.log
    force_color        = True

    [ssh_connection]
    ssh_args = -o ControlMaster=auto -o ControlPersist=60s -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  EOF
}

resource "local_file" "ansible_inventory" {
  filename = "${local.ansible_dir}/inventory.ini"
  content  = <<-EOF
    [enclave_gpu]
    ${aws_instance.g4dn_enclave.public_ip} ansible_user=ec2-user ansible_ssh_private_key_file=./${local.ssh_key_filename}
  EOF
}

resource "terraform_data" "wait_for_ssh" {
  triggers_replace = [
    aws_instance.g4dn_enclave.id
  ]

  depends_on = [
    aws_instance.g4dn_enclave,
    local_sensitive_file.host_private_key_pem,
    local_file.ansible_cfg,
    local_file.ansible_inventory
  ]

  provisioner "local-exec" {
    interpreter = ["/bin/bash", "-c"]
    working_dir = local.ansible_dir
    command     = <<-EOT
      set -euo pipefail
      until ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -i ${local.ssh_key_filename} ec2-user@${aws_instance.g4dn_enclave.public_ip} "echo 'SSH is ready'"; do
        echo "Waiting for EC2 SSH daemon to initialize..."
        sleep 5
      done
    EOT
  }
}