FROM python:3.14

# 1. Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Set up the virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 3. Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. One unprivileged user per concurrent run (must match UID_BASE/UID_POOL_SIZE in server.py)
RUN for i in $(seq 0 7); do \
      uid=$((61000 + i)); \
      groupadd -g $uid sb$uid && useradd -M -N -u $uid -g $uid -s /usr/sbin/nologin sb$uid; \
    done

# 5. Prebuild matplotlib's font cache; copied into each run's workdir so the
#    read-only rootfs doesn't force a rebuild on every import
RUN MPLCONFIGDIR=/opt/mpl-seed python -c "import matplotlib.pyplot" \
    && chmod -R a+rX /opt/mpl-seed

# 6. Copy the application code
COPY server.py .

# 7. Configure the runtime
ENV PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]