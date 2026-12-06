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

output "resource_group_name" {
  description = "AWS Resource Group tracking this deployment"
  value       = aws_resourcegroups_group.enclave_resources.name
}

output "instance_public_ip" {
  description = "Public IP address of the EC2 instance"
  value       = aws_instance.g4dn_enclave.public_ip
}

output "ssh_command" {
  description = "Ready-to-use SSH command from aws/infra/terraform"
  value       = "ssh -i ../ansible/${local.ssh_key_filename} ec2-user@${aws_instance.g4dn_enclave.public_ip}"
}

output "run_ansible_command" {
  description = "Manual command to run the Ansible playbook with live output"
  value       = "cd ../ansible && ansible-playbook setup_enclave.yml"
}