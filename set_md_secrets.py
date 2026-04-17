import os
import subprocess

from dotenv import load_dotenv

def set_secrets():
    """
    Sets API secrets in Modal from environment variables.
    """
    print("🔐 Setting secrets...")
    
    _ = load_dotenv()

    # Fetch secrets from environment variables
    huggingface_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    # wandb_api_key = os.getenv("WANDB_API_KEY", "")

    # Warn if any secret is missing
    if not huggingface_token:
        print("⚠️ Warning: Some environment variables are missing!")

    # Define the secret name
    secret_name = "general"

    # Prepare key-value pairs
    keyvalues = [
        f"HUGGINGFACEHUB_API_TOKEN={huggingface_token}",
        # f"WANDB_API_KEY={wandb_api_key}"
    ]

    # Construct the command
    secret_command = ["modal", "secret", "create", "--force", secret_name, *keyvalues]

    # Run the command
    subprocess.run(secret_command, text=True, check=True)

    print("✅ Secrets have been set successfully!")

if __name__ == "__main__":

    # Example usage:
    set_secrets()
1