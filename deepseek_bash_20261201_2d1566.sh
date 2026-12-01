curl -X POST "https://api.avito.ru/messenger/v1/subscriptions" \
  -H "Authorization: Bearer ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://your-domain.ru/webhook/change-me-webhook"}'