################################################################################
# OUTPUTS
################################################################################

output "resource_group_name" {
  description = "AWS Resource Group tracking this deployment"
  value       = aws_resourcegroups_group.enclave_resources.name
}

output "instance_public_ip" {
  description = "Public IP address of the EC2 instance"
  value       = aws_instance.g4dn_enclave.public_ip
}

output "ssh_command" {
  description = "Ready-to-use SSH command"
  value       = "ssh -i ${local_sensitive_file.private_key_pem.filename} ec2-user@${aws_instance.g4dn_enclave.public_ip}"
}