# Docker & GitHub Actions Deployment to AWS

## Notes

- Set IAM user with proper permissions to read/write to ECR and ECS
- Grant public access in VPC by set "Anywhere-IPv4" in security group (super important, waste me at least 3 hours)
- Matrix variables in GitHub actions can't be passed through so have to create jobs separately for eace folder
- For fully stop service in ECS, update desired task to 0, then stop the task manually
