#!/usr/bin/env bash
# Diagnostic summary for the live `minimal` attack — only counts activity SINCE
# the most recent miner boot, so the aggregate is a clean post-deploy signal.
ERR=/root/.pm2/logs/perturb-miner-minpix-error.log
echo "=== miner status ==="
PM2_HOME=/root/.pm2 /opt/nvm/versions/node/v24.14.1/bin/pm2 describe perturb-miner-minpix 2>/dev/null \
  | grep -E "status|restarts|uptime" | head -3

START=$(grep -an "Min-pix miner started" "$ERR" | tail -1 | cut -d: -f1)
START=${START:-1}
RECENT=$(tail -n +"$START" "$ERR")

echo
echo "=== cache-MISS results since last boot (genuine minimal attacks) ==="
echo "$RECENT" | grep -aE "flipped=(True|False)" | tail -20 | \
  sed -E 's/.*task=([0-9-]+).*K=([0-9]+)\/[0-9]+.*attack_ms=([0-9]+).*est_score_local=([0-9.A-Z]+).*flipped=([A-Za-z]+).*true=.([^\x27]+)./K=\2  attack_ms=\3  score=\4  flip=\5  label=\6/' \
  || echo "(no cache-miss attacks since last boot yet)"
echo
echo "=== aggregate since last boot (flipped=True only) ==="
echo "$RECENT" | grep -aE "flipped=True" | grep -oE "est_score_local=[0-9.]+" | sed 's/est_score_local=//' | \
  awk '{n++;s+=$1; if($1<mn||n==1)mn=$1; if($1>mx)mx=$1} END{if(n)printf "n=%d  mean=%.4f  min=%.4f  max=%.4f\n",n,s/n,mn,mx; else print "no minimal solves since last boot yet"}'
echo "fails since boot (flipped=False): $(echo "$RECENT" | grep -acE "flipped=False")"
echo "max attack_ms since boot: $(echo "$RECENT" | grep -aoE "attack_ms=[0-9]+" | sed 's/attack_ms=//' | sort -n | tail -1)ms (budget 6000, +~1.4s RTT — watch vs 10s timeout)"
echo
echo "=== cache healing progress (self-upgrading cache) ==="
echo "$RECENT" | grep -aoE "refine_quality=[0-9]+ stale_upgrades=[0-9]+" | tail -1 | sed 's/^/latest: /'
echo "stale entries re-attacked this session: $(echo "$RECENT" | grep -ac "CACHE_STALE_UPGRADE")"
