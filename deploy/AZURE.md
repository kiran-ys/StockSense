# Deploying StockSense on Azure for Students (no credit card)

Total time ≈ 20 minutes. Uses the **$100 Azure for Students credit** — no card needed, only a college email.
You do steps 1–4 in your browser and on your Mac; step 5 is one command.

## 1. Activate Azure for Students
<https://azure.microsoft.com/free/students> → **Start free** → sign in (or create a Microsoft account) →
verify with your **college email** (e.g. `@sapthagiri…`, `.ac.in`, `.edu.in`) → accept. You land in the Azure portal with
the *Azure for Students* subscription. Credit lasts 12 months and can be renewed while you are a student.

## 2. Create an SSH key on your Mac (once)
```bash
ssh-keygen -t ed25519 -f ~/.ssh/stocksense_azure -C stocksense
cat ~/.ssh/stocksense_azure.pub      # copy this whole line for step 3
```

## 3. Create the server — portal → **Virtual machines** → **Create** → *Azure virtual machine*
| Setting | Value |
|---|---|
| Subscription | **Azure for Students** |
| Resource group | Create new: `stocksense-rg` |
| Virtual machine name | `stocksense` |
| Region | **(Asia Pacific) Central India** (or South India) |
| Image | **Ubuntu Server 24.04 LTS – x64 Gen2** |
| Size | **Standard_B1ms** (1 vCPU, 2 GiB) — ≈ $15/month, so the credit lasts ~6 months. *(B2s = faster, ≈ 2× cost)* |
| Authentication type | **SSH public key** |
| Username | `azureuser` |
| SSH public key source | **Use existing public key** → paste the line from step 2 |
| Public inbound ports | **Allow selected ports** → tick **SSH (22), HTTP (80), HTTPS (443)** |
| Disks → OS disk type | **Standard SSD** (cheaper, enough) |

**Review + create → Create.** When it finishes, open the VM and note the **Public IP address**.
Do **not** enable *Auto-shutdown* — the daily update runs at 18:45 IST.

## 4. (Recommended) Cost alert
Portal → **Cost Management → Budgets → Add** → amount **$15/month**, alert at 80% to your email.

## 5. Deploy from your Mac
```bash
cd ~/StockSense
SSH_KEY=~/.ssh/stocksense_azure deploy/deploy.sh azureuser@<PUBLIC-IP>
```
It prints the address (e.g. `https://20-193-1-2.sslip.io`) and the dashboard user. Get the password with:
```bash
ssh -i ~/.ssh/stocksense_azure azureuser@<PUBLIC-IP> sudo cat /opt/stocksense/deploy/.dashboard_password
```

## 6. After deploying
- Stop the Mac's own schedule (the deploy script prints the command) so two systems don't scrape the same data.
- Recommended: Telegram alerts — add `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` to `/opt/stocksense/deploy/.env.prod`
  on the server, then `cd /opt/stocksense/deploy && sudo docker compose -f docker-compose.prod.yml --env-file .env.prod up -d`.
- Updates: commit on your Mac, then run the step-5 command again (server data is kept).
- To pause spending: portal → VM → **Stop** (data kept; the daily runs stop too). **Delete** the resource group to remove everything.
