# Notes on chapter_transformers/further-reading.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 06:11 UTC)

- d954cc7d: У джерелі ту саму величину наведено для кількості параметрів і FLOPs. Це номінальна кількість параметрів і операцій множення з накопиченням на токен у матричних проєкціях. У підрозділі про закони масштабування кожна така операція відповідає двом FLOPs. Округлення ширини робить збіг бюджетів наближеним.
- 0dafd3cd: У джерелі поглинання ймовірнісної маси приписано знаменнику функції softmax. У перекладі уточнено, що знаменник містить внески початкових токенів, а ймовірнісна маса припадає на самі токени, як у підрозділі про кеш ключів і значень.
- cdf6bdea: В англійському тексті для ModernBERT указано SwiGLU. У перекладі вжито GeGLU згідно з описом архітектури в розділі 2.1.1 [статті про ModernBERT](https://aclanthology.org/2025.acl-long.127.pdf).
- `66927834`: Orthographic consistency with kv-cache.md
- `70d88e79`: §6 remove English glosses in caption
- `ee13b226`: Orthographic consistency with index.md and gpt.md
- `e0c720ff`: §5 ungrouped 4-digit integer
- `bca33215`: §3 replace 'при цьому' calque
