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