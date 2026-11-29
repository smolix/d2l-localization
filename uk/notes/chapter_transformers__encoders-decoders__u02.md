# Notes on chapter_transformers/encoders-decoders.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 06:11 UTC)

- bf5e822e: у наведеній реалізації `DecoderBlock` приймає маски, а `EncoderDecoder` їх не передає. Для перевірки в цій вправі потрібно передати побудовані маски відповідним шарам.
- 3b90a346: хибне числове попередження. «1-layer» передано як «одношаровий».
