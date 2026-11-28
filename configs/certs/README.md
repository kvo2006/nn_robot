# TLS-сертификаты

`russian_trusted_root_ca.pem` и `russian_trusted_sub_ca.pem` — официальные CA Минцифры,
нужные для проверки цепочки `*.tbank.ru` / MOEX на этой машине.

Источник (скачано 2026-11-28):
- https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt
- https://gu-st.ru/content/lending/russian_trusted_sub_ca_pem.crt

SHA256:
- root: `936a43fea6e8e525bcc0f81acd9c3d21b4fc4b9b68acea7906d698005afc6504`
- sub:  `f0ae589f36774f29ef3648f7984b08d42fcce6f1ffeeb6236d773daeb2744ea6`

`ca_bundle.pem` = certifi + root + sub. Используется для REST/gRPC/MOEX с проверкой TLS.
`CERT_NONE` для торговых запросов запрещён.

Проверить цепочку:

```powershell
.\scripts\run.ps1 -c "import ssl,urllib.request; ctx=ssl.create_default_context(cafile='configs/certs/ca_bundle.pem'); print(urllib.request.urlopen('https://iss.moex.com/iss/engines/futures/markets/forts/securities.json?iss.meta=off&iss.only=securities&securities.columns=SECID', context=ctx, timeout=15).status)"
```
