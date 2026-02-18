#!/bin/bash
echo "Generating traffic to populate Grafana metrics..."
for i in {1..100}; do
  # Get recommendation
  RESP=$(curl -s -X POST http://localhost:8000/api/v1/recommend \
    -H "Content-Type: application/json" \
    -d "{\"context\":{\"user_id\":\"user_$(printf %04d $i)\",\"age\":$((20 + RANDOM % 40)),\"device\":\"mobile\",\"time_of_day\":\"evening\",\"price_sensitivity\":\"medium\",\"preferred_categories\":[\"electronics\"]},\"num_recommendations\":3}")
  
  REQUEST_ID=$(echo $RESP | python3 -c "import sys,json; print(json.load(sys.stdin)['request_id'])" 2>/dev/null)
  
  if [ ! -z "$REQUEST_ID" ]; then
    # 30% chance of feedback
    if [ $((RANDOM % 10)) -lt 3 ]; then
      ACTION=$([ $((RANDOM % 10)) -lt 2 ] && echo "purchase" || echo "click")
      curl -s -X POST http://localhost:8000/api/v1/feedback \
        -H "Content-Type: application/json" \
        -d "{\"request_id\":\"$REQUEST_ID\",\"user_id\":\"user_$(printf %04d $i)\",\"item_id\":\"prod_0001\",\"reward_type\":\"$ACTION\"}" > /dev/null
    fi
  fi
  
  echo -ne "\rSent $i/100 requests"
done
echo -e "\n✅ Done! Wait 30 seconds then refresh Grafana"
