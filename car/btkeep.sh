#!/bin/bash
# 保活"配置里的输出设备"（读 audio_config.json 的 output MAC）
while true; do
  MAC=$(/home/pi/cvenv/bin/python -c "import json,re;o=json.load(open('/home/pi/audio_config.json')).get('output','');m=re.search(r'DEV=([0-9A-Fa-f:]{17})',o);print(m.group(1) if m else '')" 2>/dev/null)
  if [ -n "$MAC" ]; then
    if ! bluetoothctl info "$MAC" 2>/dev/null | grep -q 'Connected: yes'; then
      bluetoothctl connect "$MAC" >/dev/null 2>&1
    fi
  fi
  sleep 20
done
