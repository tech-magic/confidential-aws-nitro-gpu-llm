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
  home_ip_cidr = "${chomp(data.http.my_public_ip.response_body)}/32"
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
# 4. SSH KEY GENERATION & LOCAL STORAGE
################################################################################

resource "tls_private_key" "enclave_ssh_key" {
  algorithm = "ED25519"
}

resource "aws_key_pair" "enclave_key_pair" {
  key_name   = "${local.project_prefix}-key"
  public_key = tls_private_key.enclave_ssh_key.public_key_openssh
}

resource "local_sensitive_file" "private_key_pem" {
  content         = tls_private_key.enclave_ssh_key.private_key_openssh
  filename        = "${path.module}/${local.project_prefix}-key.pem"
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
  key_name               = aws_key_pair.enclave_key_pair.key_name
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
# 6. ANSIBLE CONFIGURATION & AUTOMATED EXECUTION
################################################################################

# Generate ansible.cfg to disable interactive host-key prompts and set defaults
resource "local_file" "ansible_cfg" {
  filename = "${path.module}/ansible.cfg"
  content  = <<-EOF
    [defaults]
    inventory          = ./inventory.ini
    remote_user        = ec2-user
    private_key_file   = ./${basename(local_sensitive_file.private_key_pem.filename)}
    host_key_checking  = False
    interpreter_python = auto_silent

    [ssh_connection]
    ssh_args = -o ControlMaster=auto -o ControlPersist=60s -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  EOF
}

# Generate dynamic inventory.ini populated with the new EC2 public IP
resource "local_file" "ansible_inventory" {
  filename = "${path.module}/inventory.ini"
  content  = <<-EOF
    [enclave_gpu]
    ${aws_instance.g4dn_enclave.public_ip} ansible_user=ec2-user ansible_ssh_private_key_file=./${basename(local_sensitive_file.private_key_pem.filename)}
  EOF
}

# Wait for SSH to become reachable, then run the Ansible playbook automatically
resource "terraform_data" "run_ansible" {
  # Re-trigger if the EC2 instance is recreated or the playbook changes
  triggers_replace = [
    aws_instance.g4dn_enclave.id,
    filesha256("${path.module}/setup_enclave.yml")
  ]

  depends_on = [
    aws_instance.g4dn_enclave,
    local_sensitive_file.private_key_pem,
    local_file.ansible_cfg,
    local_file.ansible_inventory
  ]

  provisioner "local-exec" {
    working_dir = path.module
    command     = <<-EOT
      until ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -i ${basename(local_sensitive_file.private_key_pem.filename)} ec2-user@${aws_instance.g4dn_enclave.public_ip} "echo 'SSH is ready'"; do
        echo "Waiting for EC2 SSH daemon to initialize..."
        sleep 5
      done
      ANSIBLE_CONFIG=./ansible.cfg ansible-playbook -i inventory.ini setup_enclave.yml
    EOT
  }
}
