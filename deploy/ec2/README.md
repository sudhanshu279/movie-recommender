# Single EC2 Interview Deployment Guide

Run the entire stack (Streamlit, FastAPI, PostgreSQL, Redis) on **one EC2 instance** that you can **start before interviews** and **stop afterward** to minimize AWS cost.

## 1. Launch One EC2 Instance
- **AMI:** Ubuntu Server 24.04 LTS
- **Instance type:** `t3.small` (2 vCPU, 2 GB RAM) or `t3.medium` (4 GB RAM recommended if running `GRU4Rec` training on the box)
- **Storage:** 20 GB gp3
- **Security Group inbound rules:**
  - `22` (SSH) — restrict to *My IP*
  - `8000` (FastAPI) — restrict to *My IP* or your demo audience
  - `8501` (Streamlit UI) — restrict to *My IP* or your demo audience

## 2. One-Time Setup
```bash
ssh ubuntu@<EC2_PUBLIC_IP>
curl -sSL https://raw.githubusercontent.com/sudhanshu279/movie-recommender/main/deploy/ec2/setup.sh | bash
# Log out and back in so docker group permissions apply
git clone https://github.com/sudhanshu279/movie-recommender.git
cd movie-recommender
cp .env.example .env
# Edit .env with a strong POSTGRES_PASSWORD
nano .env
```

## 3. Train & Start the Stack
```bash
docker compose build
docker compose run --rm api python -m src.train
docker compose run --rm api python -m src.benchmark
docker compose up -d
```

- Streamlit UI: `http://<EC2_PUBLIC_IP>:8501`
- FastAPI Docs: `http://<EC2_PUBLIC_IP>:8000/docs`
- Monitoring Summary: `http://<EC2_PUBLIC_IP>:8000/metrics/summary`

## 4. Before & After Interviews (Cost Saving)
- **Before interview:** Start the instance from the AWS Console (or `aws ec2 start-instances --instance-ids <ID>`). Because containers use `restart: unless-stopped`, PostgreSQL, Redis, FastAPI, and Streamlit come back automatically.
- **After interview:** Stop the instance (`aws ec2 stop-instances --instance-ids <ID>`). You pay only for the 20 GB EBS volume while stopped.
