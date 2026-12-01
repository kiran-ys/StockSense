# Deploying StockSense on Oracle Cloud Free Tier (needs a credit card for verification — see AZURE.md for a no-card option)

Total time ≈ 20 minutes. Cost: ₹0 (Always Free). You do steps 1–4 in your browser; step 5 is one command on your Mac.

## 1. Create the account
<https://www.oracle.com/cloud/free/> → **Start for free**. Choose a home region close to you (**India West (Mumbai)** or
**India South (Hyderabad)**). A card is needed for identity verification; Always-Free resources are not charged.

## 2. Create an SSH key on your Mac (once)
```bash
ssh-keygen -t ed25519 -f ~/.ssh/stocksense_oracle -C stocksense
cat ~/.ssh/stocksense_oracle.pub      # copy this line for step 3
```

## 3. Create the server (Compute → Instances → Create instance)
| Setting | Value |
|---|---|
| Name | `stocksense` |
| Image | **Canonical Ubuntu 24.04** (or 22.04) |
| Shape | **Ampere · VM.Standard.A1.Flex**, 2 OCPUs, 12 GB memory (Always Free eligible) |
| Networking | default VCN, **assign a public IPv4 address** |
| SSH keys | **Paste public key** → the line from step 2 |

Create, wait until it shows **Running**, and note the **Public IP address**.
If it says "Out of capacity", try another availability domain, or 1 OCPU / 6 GB, or retry later.

## 4. Open the web ports (Networking)
Instance page → **Subnet** link → **Security Lists** → *Default Security List* → **Add Ingress Rules**:
- Source CIDR `0.0.0.0/0`, IP protocol TCP, destination port **80**
- Source CIDR `0.0.0.0/0`, IP protocol TCP, destination port **443**

## 5. Deploy from your Mac
```bash
cd ~/StockSense
SSH_KEY=~/.ssh/stocksense_oracle deploy/deploy.sh ubuntu@<PUBLIC-IP>
```
It prints the address (e.g. `https://140-238-1-2.sslip.io`) and the dashboard user. Get the password with:
```bash
ssh -i ~/.ssh/stocksense_oracle ubuntu@<PUBLIC-IP> sudo cat /opt/stocksense/deploy/.dashboard_password
```

## 6. After deploying
- Stop the Mac's own schedule so two systems don't scrape the same data (the deploy script prints the command).
- Recommended: add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to `/opt/stocksense/deploy/.env.prod` on the server
  (macOS notifications don't exist there), then `docker compose -f docker-compose.prod.yml --env-file .env.prod up -d`.
- Updates later: commit on your Mac, then run `SSH_KEY=~/.ssh/stocksense_oracle deploy/deploy.sh ubuntu@<PUBLIC-IP>` again (server data is kept).
- Optional custom domain: point an A record to the IP and pass it: `deploy/deploy.sh ubuntu@<IP> stocksense.yourdomain.com`.
