# Alur kerja tim (3 orang)

1. `main` selalu dalam keadaan jalan. Jangan push langsung ke `main`.
2. Setiap orang kerja di branch sendiri: `feat/preprocessing`, `feat/features`, `feat/modelling`.
3. Commit kecil dan sering, pesan jelas (contoh: `add slang normalization`).
4. Buka Pull Request ke `main`, minta minimal 1 teman me-review, lalu merge.
5. Sebelum mulai kerja: `git pull origin main`.
6. Semua eksperimen menulis 1 baris ke `results.csv` dengan kolom yang sama.
7. Seed selalu 42 kecuali sedang menguji stabilitas.
8. Kode yang diadaptasi dari sumber lain wajib dicantumkan di bagian Atribusi README.
