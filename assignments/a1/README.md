![Perplexity](https://img.shields.io/badge/perplexity-000000?style=for-the-badge&logo=perplexity&logoColor=088F8F)
![GitHub Copilot](https://img.shields.io/badge/github_copilot-8957E5?style=for-the-badge&logo=github-copilot&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-%23FF9900.svg?style=for-the-badge&logo=amazon-aws&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)

# A1 - First MLOps Pipeline

Deploy the model that you built in A0 "into production". For this assignment, that means running it on AWS in an EC2 instance with a REST-ish interface so anyone from the internet can send a request and get a prediction in return.

IP address on 11/4/2024 during course time:

``` text
54.200.177.174
```

## Summary

### What I did

- Used results from A0 to create a Python package that can be imported and used to make predictions.
- Created a FastAPI app that exposes an endpoint for making predictions using the model.
- Containerized the FastAPI app using Docker.
- Set up an AWS ECR/ECS to host the Docker container and run the app
- Set up github actions to automatically build and deploy the Docker container to AWS on each push to main branch. (Hardest part: make it work based on folder update, not whole repo update)

### Easy part

- Convert A0 to a usable Python package.
- Make a fastapi app.

### Hard part

- Set up AWS
- SET UP AWS
- sET uP aws

## AWS Implementation Screenshots

### AWS ECR Repository
The Docker image is stored in AWS Elastic Container Registry (ECR):

![AWS ECR repo](./report/AWS%20ECR%20repo.png)

### AWS ECS Service and Task
The containerized application runs on AWS ECS with Fargate launch type:

![AWS service and task](./report/AWS%20service%20and%20task.png)

### AWS ECS Cluster
The ECS cluster managing the deployed services:

![AWS cluster](./report/AWS%20cluster.png)

## Citation of AI tool used

This work was completed with the assistance of Perplexity and GitHub Copilot:

- Perplexity was used to help understand concepts and provide detailed explanations.
- GitHub Copilot was used to help generate code snippets and provide suggestions.
