FROM node:24-bookworm-slim

# Install Python and virtual environment support.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Create a Python environment inside the container.
RUN python3 -m venv /opt/venv

ENV NODE_ENV=production
ENV PYTHON_EXECUTABLE=/opt/venv/bin/python
ENV PYTHONUNBUFFERED=1

WORKDIR /app/backend

# Install Express/backend dependencies.
# npm ci requires a committed package-lock.json.
COPY backend/package*.json ./
RUN npm ci --omit=dev

# Install Python extraction dependencies.
COPY Extraction/requirements.txt /app/Extraction/requirements.txt
RUN /opt/venv/bin/python -m pip install --no-cache-dir \
    -r /app/Extraction/requirements.txt

# Copy application code.
COPY backend/ /app/backend/
COPY Extraction/ /app/Extraction/
COPY shared/ /app/shared/

CMD ["node", "server.js"]
