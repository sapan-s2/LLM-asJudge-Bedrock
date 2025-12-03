Steps to Build and Run the Docker Image
Create a requirements.txt File:

Generate a requirements.txt file with your project dependencies:
Build the Docker Image:

Run the following command to build the Docker image:
Run the Docker Container:

Run the container using the following command:
The -v ~/.aws:/root/.aws flag mounts your local AWS credentials into the container.
Test the Application:

# Sample Output log
Refer sample-output.json to understand metrics