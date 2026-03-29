# 1. Use a stable Python 3.10 base (Avoids the PPA/Ubuntu errors)
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install minimal system tools (if needed for pip installs)
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy and Install Python dependencies first (Faster rebuilding)
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy your train.py and other local files
COPY . .

# 6. Set the entrypoint for Edge Impulse to trigger the training
ENTRYPOINT ["python", "-u", "train.py"]

