Create one folder per evaluation sample:

```text
data/raw/samples/
  sample-001/
    document.pdf
    expected.json
```

`expected.json` should look like:

```json
{
  "question": "What is the total due?",
  "key_values": {
    "invoice_number": "INV-1001",
    "invoice_date": "2026-05-10",
    "total_amount": "$125.00"
  }
}
```
