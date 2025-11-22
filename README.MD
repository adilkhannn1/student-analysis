# Student Data Analysis

4.8M жолдан туратын CSV файлын талдау.

## Орнату

```bash
pip install pandas numpy
```

## Қолдану

```bash
python student_analysis.py
```

Егер `student_data_4.8M.csv` файлы жоқ болса, автоматты турде тест деректерін генерациялайды.

## Функционал

- Негізгі статистика (орташа, медиана, мода, стд.ауытқу)
- Жас бойынша талдау
- Баға категориялары (A, B, C, D, F)
- TOP-10 есімдер мен тегілер

## Натижелер

Барлық натижелер `analysis_results/` папкасында сақталады:
- `results.json` - толық JSON натижелері
- `basic_stats.csv` - негізгі статистика
- `age_analysis.csv` - жас бойынша талдау
- `grade_dist.csv` - баға категориялары
- `top_names.csv` - TOP-10 есімдер
- `top_lastnames.csv` - TOP-10 тегілер

## Техникалық детальдар

- Chunk processing колданылады (100,000 жол/chunk)
- Жады тиімді пайдаланылады
- Медиана ушін sampling қолданылады