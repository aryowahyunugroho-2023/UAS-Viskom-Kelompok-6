# Gunakan image python slim sesuai referensimu
FROM python:3.10.19-slim

# Setup user non-root (Wajib untuk Hugging Face Spaces agar aman & tidak error permission)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Set working directory
WORKDIR $HOME/app

# Install system dependencies (sebagai root sebentar, lalu kembali ke user)
USER root
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
USER user

# Copy requirements
COPY --chown=user requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh source code
COPY --chown=user . .

# Expose port (Sesuai standar HF Spaces)
EXPOSE 7860

# Command start
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860"]