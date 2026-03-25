# gunicorn.conf.py — Production Configuration
# =============================================
# Used by Render, Railway, and other PaaS platforms

import os

# Server
bind    = f"0.0.0.0:{os.environ.get('PORT', '5000')}"
workers = 1         # Keep at 1 due to TF model memory; use gevent for concurrency
threads = 4
worker_class      = "sync"
worker_connections = 1000
timeout           = 120     # Generous timeout for model inference
keepalive         = 5

# Logging
loglevel     = "info"
accesslog    = "-"
errorlog     = "-"
capture_output = True

# Process naming
proc_name = "ecg-arrhythmia-api"

# Memory
max_requests         = 500
max_requests_jitter  = 50
preload_app          = True   # Load model once, share across workers
