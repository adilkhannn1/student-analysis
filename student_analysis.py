import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import json
import time
import os

# Конфигурация
CHUNK_SIZE = 100_000
INPUT_FILE = "student_data_4.8M.csv"
OUTPUT_DIR = "analysis_results"

# Баға категориялары
GRADE_CATEGORIES = {
    'A (90-100)': (90, 100),
    'B (80-89)': (80, 89),
    'C (70-79)': (70, 79),
    'D (60-69)': (60, 69),
    'F (0-59)': (0, 59)
}


class StudentAnalyzer:
    def __init__(self, filename, chunk_size=CHUNK_SIZE):
        self.filename = filename
        self.chunk_size = chunk_size
        
        # Санагыштар
        self.total = 0
        self.age_sum = 0
        self.score_sum = 0
        self.age_sq_sum = 0
        self.score_sq_sum = 0
        
        self.age_min = 999
        self.age_max = 0
        self.score_min = 999
        self.score_max = 0
        
        self.age_counts = Counter()
        self.score_counts = Counter()
        self.grade_counts = Counter()
        self.name_counts = Counter()
        self.lastname_counts = Counter()
        self.name_scores = defaultdict(list)
        self.age_stats = defaultdict(lambda: {'count': 0, 'sum': 0})
        
        # Медиана ушин sample
        self.age_samples = []
        self.score_samples = []
        
        self.results = {}
        self.times = {}

    def get_grade(self, score):
        for grade, (low, high) in GRADE_CATEGORIES.items():
            if low <= score <= high:
                return grade
        return 'F (0-59)'

    def process_chunk(self, chunk):
        self.total += len(chunk)
        
        ages = chunk['age'].values
        scores = chunk['score'].values
        
        # Жас статистикасы
        self.age_sum += ages.sum()
        self.age_sq_sum += (ages ** 2).sum()
        self.age_min = min(self.age_min, ages.min())
        self.age_max = max(self.age_max, ages.max())
        
        # Балл статистикасы
        self.score_sum += scores.sum()
        self.score_sq_sum += (scores ** 2).sum()
        self.score_min = min(self.score_min, scores.min())
        self.score_max = max(self.score_max, scores.max())
        
        # Мода ушин
        self.age_counts.update(ages)
        self.score_counts.update(scores)
        
        # Медиана ушин sample алу
        idx = np.random.choice(len(chunk), min(1000, len(chunk)), replace=False)
        self.age_samples.extend(ages[idx])
        self.score_samples.extend(scores[idx])
        
        # Жас бойынша
        for age, score in zip(ages, scores):
            self.age_stats[age]['count'] += 1
            self.age_stats[age]['sum'] += score
        
        # Баға категориялары
        for s in scores:
            self.grade_counts[self.get_grade(s)] += 1
        
        # Есимдер
        for name, score in zip(chunk['student_name'].values, scores):
            parts = str(name).split()
            if len(parts) >= 2:
                first, last = parts[0], parts[-1]
                self.name_counts[first] += 1
                self.lastname_counts[last] += 1
                self.name_scores[first].append(score)

    def calc_stats(self):
        n = self.total
        
        age_mean = self.age_sum / n
        score_mean = self.score_sum / n
        
        age_var = (self.age_sq_sum / n) - (age_mean ** 2)
        score_var = (self.score_sq_sum / n) - (score_mean ** 2)
        
        return {
            'total_students': n,
            'age': {
                'mean': round(age_mean, 2),
                'median': round(np.median(self.age_samples), 2),
                'mode': self.age_counts.most_common(1)[0][0],
                'std': round(np.sqrt(max(0, age_var)), 2),
                'min': int(self.age_min),
                'max': int(self.age_max)
            },
            'score': {
                'mean': round(score_mean, 2),
                'median': round(np.median(self.score_samples), 2),
                'mode': self.score_counts.most_common(1)[0][0],
                'std': round(np.sqrt(max(0, score_var)), 2),
                'min': int(self.score_min),
                'max': int(self.score_max)
            }
        }

    def get_age_analysis(self):
        age_groups = {}
        for age, data in sorted(self.age_stats.items()):
            avg = data['sum'] / data['count'] if data['count'] > 0 else 0
            age_groups[int(age)] = {
                'count': data['count'],
                'avg_score': round(avg, 2)
            }
        
        best = max(age_groups.items(), key=lambda x: x[1]['avg_score'])
        
        return {
            'groups': age_groups,
            'best_age': {
                'age': best[0],
                'avg_score': best[1]['avg_score'],
                'count': best[1]['count']
            }
        }

    def get_grade_dist(self):
        dist = {}
        for grade in GRADE_CATEGORIES:
            cnt = self.grade_counts.get(grade, 0)
            pct = (cnt / self.total * 100) if self.total > 0 else 0
            dist[grade] = {
                'count': cnt,
                'percent': round(pct, 2)
            }
        return dist

    def get_name_analysis(self):
        top_names = []
        for name, cnt in self.name_counts.most_common(10):
            scores = self.name_scores.get(name, [])
            avg = np.mean(scores) if scores else 0
            top_names.append({
                'name': name,
                'count': cnt,
                'avg_score': round(avg, 2)
            })
        
        top_lastnames = [
            {'name': n, 'count': c}
            for n, c in self.lastname_counts.most_common(10)
        ]
        
        return {
            'top_names': top_names,
            'top_lastnames': top_lastnames
        }

    def analyze(self):
        start = time.time()
        
        print("=" * 50)
        print("СТУДЕНТТЕР ДЕРЕКТЕРІН ТАЛДАУ")
        print("=" * 50)
        print(f"Файл: {self.filename}")
        print(f"Chunk size: {self.chunk_size:,}")
        
        print("\nДеректерді оқу...")
        t1 = time.time()
        
        chunk_num = 0
        for chunk in pd.read_csv(self.filename, chunksize=self.chunk_size):
            self.process_chunk(chunk)
            chunk_num += 1
            if chunk_num % 10 == 0:
                print(f"  {self.total:,} жол оқылды...")
        
        self.times['processing'] = round(time.time() - t1, 2)
        print(f"Оқу аяқталды: {self.total:,} жол, {self.times['processing']} сек")
        
        print("\nСтатистиканы есептеу...")
        t2 = time.time()
        
        self.results = {
            'metadata': {
                'file': self.filename,
                'total_records': self.total,
                'chunk_size': self.chunk_size
            },
            'basic_stats': self.calc_stats(),
            'age_analysis': self.get_age_analysis(),
            'grade_distribution': self.get_grade_dist(),
            'name_analysis': self.get_name_analysis()
        }
        
        self.times['calculation'] = round(time.time() - t2, 2)
        self.times['total'] = round(time.time() - start, 2)
        self.results['metadata']['times'] = self.times
        
        return self.results

    def save_results(self, output_dir=OUTPUT_DIR):
        os.makedirs(output_dir, exist_ok=True)
        
        # numpy типтерди python типтерине айландыру
        def convert(obj):
            if isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj
        
        # JSON
        with open(f"{output_dir}/results.json", 'w', encoding='utf-8') as f:
            json.dump(convert(self.results), f, ensure_ascii=False, indent=2)
        
        # Негізгі статистика CSV
        stats = self.results['basic_stats']
        df = pd.DataFrame([
            ['Жалпы студенттер', stats['total_students']],
            ['Орташа жас', stats['age']['mean']],
            ['Жас медианасы', stats['age']['median']],
            ['Жас модасы', stats['age']['mode']],
            ['Жас стд.ауытқуы', stats['age']['std']],
            ['Мин жас', stats['age']['min']],
            ['Макс жас', stats['age']['max']],
            ['Орташа балл', stats['score']['mean']],
            ['Балл медианасы', stats['score']['median']],
            ['Балл модасы', stats['score']['mode']],
            ['Балл стд.ауытқуы', stats['score']['std']],
            ['Мін балл', stats['score']['min']],
            ['Макс балл', stats['score']['max']]
        ], columns=['Метрика', 'Мән'])
        df.to_csv(f"{output_dir}/basic_stats.csv", index=False)
        
        # Жас талдауы CSV
        age_data = [[age, d['count'], d['avg_score']] 
                    for age, d in self.results['age_analysis']['groups'].items()]
        pd.DataFrame(age_data, columns=['Жас', 'Саны', 'Орт.балл']).to_csv(
            f"{output_dir}/age_analysis.csv", index=False)
        
        # Баға болу CSV
        grade_data = [[g, d['count'], d['percent']] 
                      for g, d in self.results['grade_distribution'].items()]
        pd.DataFrame(grade_data, columns=['Категория', 'Саны', 'Пайызы']).to_csv(
            f"{output_dir}/grade_dist.csv", index=False)
        
        # TOP есімдер
        pd.DataFrame(self.results['name_analysis']['top_names']).to_csv(
            f"{output_dir}/top_names.csv", index=False)
        pd.DataFrame(self.results['name_analysis']['top_lastnames']).to_csv(
            f"{output_dir}/top_lastnames.csv", index=False)
        
        print(f"\nНатижелер сақталды: {output_dir}/")

    def print_results(self):
        print("\n" + "=" * 50)
        print("НӘТИЖЕЛЕР")
        print("=" * 50)
        
        s = self.results['basic_stats']
        print(f"\nЖалпы студенттер: {s['total_students']:,}")
        
        print("\nЖас статистикасы:")
        print(f"  Орташа: {s['age']['mean']}, Медиана: {s['age']['median']}, Мода: {s['age']['mode']}")
        print(f"  Стд.ауытқу: {s['age']['std']}, Диапазон: {s['age']['min']}-{s['age']['max']}")
        
        print("\nБалл статистикасы:")
        print(f"  Орташа: {s['score']['mean']}, Медиана: {s['score']['median']}, Мода: {s['score']['mode']}")
        print(f"  Стд.ауытқу: {s['score']['std']}, Диапазон: {s['score']['min']}-{s['score']['max']}")
        
        best = self.results['age_analysis']['best_age']
        print(f"\nЕң жақсы жас тобы: {best['age']} жас (орт.балл: {best['avg_score']})")
        
        print("\nБаға категориялары:")
        for g, d in self.results['grade_distribution'].items():
            print(f"  {g}: {d['count']:,} ({d['percent']}%)")
        
        print("\nTOP-10 есім:")
        for i, n in enumerate(self.results['name_analysis']['top_names'], 1):
            print(f"  {i}. {n['name']}: {n['count']:,} (орт.балл: {n['avg_score']})")
        
        print("\nTOP-10 тегі:")
        for i, n in enumerate(self.results['name_analysis']['top_lastnames'], 1):
            print(f"  {i}. {n['name']}: {n['count']:,}")
        
        t = self.times
        speed = self.total / t['total'] if t['total'] > 0 else 0
        print(f"\nОрындау уақыты: {t['total']} сек ({speed:,.0f} жол/сек)")


def generate_data(filename, rows=4_800_000):
    """Тест деректерін генерациялау"""
    print(f"Тест деректерін генерациялау: {rows:,} жол...")
    
    first_names = ['Isabella', 'Sophia', 'Avery', 'Lucas', 'Emily', 'David', 
                   'Abigail', 'James', 'Charlotte', 'Henry', 'Alexander', 
                   'Elizabeth', 'Sofia', 'Olivia', 'Emma', 'Ava', 'Mason', 
                   'Liam', 'Mia', 'Jackson', 'Benjamin', 'Noah', 'Amelia', 
                   'Daniel', 'Michael', 'William', 'Ethan', 'Jacob', 'Logan']
    
    last_names = ['Thomas', 'Robinson', 'Lopez', 'Lewis', 'Williams', 
                  'Gonzalez', 'Garcia', 'Brown', 'Jackson', 'Lee', 
                  'Hernandez', 'Thompson', 'White', 'Clark', 'Anderson', 
                  'Wilson', 'Sanchez', 'Martin', 'Moore', 'Taylor', 
                  'Johnson', 'Davis', 'Miller', 'Jones', 'Smith']
    
    chunk = 100_000
    num_chunks = rows // chunk
    
    start = time.time()
    
    with open(filename, 'w') as f:
        f.write('student_name,age,score\n')
    
    for i in range(num_chunks):
        np.random.seed(i)
        names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
                 for _ in range(chunk)]
        ages = np.random.randint(18, 26, chunk)
        scores = np.random.randint(0, 101, chunk)
        
        df = pd.DataFrame({'student_name': names, 'age': ages, 'score': scores})
        df.to_csv(filename, mode='a', header=False, index=False)
        
        if (i + 1) % 10 == 0:
            print(f"  {(i+1) * chunk:,} жол...")
    
    size = os.path.getsize(filename) / (1024 * 1024)
    print(f"Генерация аяқталды: {size:.1f} MB, {time.time()-start:.1f} сек")


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"'{INPUT_FILE}' табылмады, тест деректерін генерациялау...")
        generate_data(INPUT_FILE)
    
    analyzer = StudentAnalyzer(INPUT_FILE, CHUNK_SIZE)
    analyzer.analyze()
    analyzer.save_results()
    analyzer.print_results()
    
    print("\nТалдау аяқталды!")


if __name__ == "__main__":
    main()