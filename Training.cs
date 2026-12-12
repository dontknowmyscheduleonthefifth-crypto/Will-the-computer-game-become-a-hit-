using System.Text;
using System.Text.Json;

static class Training
{
    static Game[][] Split(Game[] rows,int n){
        var rng=new Random(731);
        var folds=Enumerable.Range(0,n).Select(_=>new List<Game>()).ToArray();
        foreach(var group in rows.GroupBy(r=>r.Y)){
            var a=group.ToArray(); rng.Shuffle(a);
            for(int i=0;i<a.Length;i++) folds[i%n].Add(a[i]);
        }
        return folds.Select(f=>f.ToArray()).ToArray();
    }
    public static double Auc(Game[] rows,double[] predictions){
        if(rows.Length!=predictions.Length || predictions.Any(p=>!double.IsFinite(p))) throw new InvalidDataException();
        double wins=0,neg=0;
        foreach(var group in rows.Zip(predictions).GroupBy(p=>p.Second).OrderBy(g=>g.Key)){
            int pos=group.Sum(p=>p.First.Y),zeros=group.Count()-pos;
            wins+=pos*(neg+zeros*0.5);
            neg+=zeros;
        }
        return wins/(neg*(rows.Length-neg));
    }
    static double Corr(Game[] games,int i,int j){
        var pairs=games.Select(g=>(x:g.X[i],y:j<0?g.Y:g.X[j])).Where(p=>double.IsFinite(p.x+p.y)).ToArray();
        double a=pairs.Average(p=>p.x),b=pairs.Average(p=>p.y);
        return pairs.Sum(p=>(p.x-a)*(p.y-b))/Math.Sqrt(pairs.Sum(p=>Math.Pow(p.x-a,2))*pairs.Sum(p=>Math.Pow(p.y-b,2)));
    }
    public static void Run(){
        var raw=Data.Read("data/train.csv"); var testRaw=Data.Read("data/test.csv");
        var sample=Data.Read(Directory.GetFiles("data","sample_submission*.csv").Single());
        var train=Data.Games(raw,true); var test=Data.Games(testRaw,false);
        if(!sample[0].SequenceEqual(new[]{"id","target"}) || !raw[0].SkipLast(1).SequenceEqual(testRaw[0])
            || train.Concat(test).DistinctBy(g=>g.Id).Count()!=train.Length+test.Length
            || !sample.Skip(1).Select(r=>r[0]).Order().SequenceEqual(test.Select(g=>g.Id).Order()))
            throw new InvalidDataException("Проверьте заголовки и id");
        var report=new StringBuilder();
        void Line(string s=""){report.AppendLine(s);Console.WriteLine(s);}
        Line("# Прогноз хита до релиза");
        Line($"\nВ train {train.Length} игр, из них {train.Sum(g=>g.Y)} хитов ({train.Average(g=>g.Y):P1}). В test {test.Length} игр. Все id уникальны.");
        Line("\n## Качество данных\n\nПропуски и выходы за допустимые границы подсчитаны раздельно. Для чисел приведена корреляция Пирсона с target по валидным парам.");
        Line("\nПризнак | Пропуски train / test | Аномалии train / test | r с target\n---|---:|---:|---:");
        foreach(var f in Data.Fields){
            int Missing(string[][] a)=>a.Skip(1).Count(r=>r[f.Index]=="");
            int Bad(string[][] a)=>a.Skip(1).Count(r=>r[f.Index]!="" && double.IsNaN(Data.Parse(f,r[f.Index])));
            string corr=f.Options==null?Corr(train,Array.IndexOf(Data.Fields,f),-1).ToString("F3"):"—";
            Line($"{f.Label} | {Missing(raw)} / {Missing(testRaw)} | {Bad(raw)} / {Bad(testRaw)} | {corr}");
        }
        Line($"\nПлатформа одна ({train.Length} игр Steam), уникальных названий {raw.Skip(1).DistinctBy(r=>r[1]).Count()}. Бюджет отсутствует у {raw.Skip(1).Count(r=>r[19]=="" )} игр train. Эти поля, id и дублирующие цены в евро и фунтах исключены.");
        Line("\n### Связи между признаками\n");
        foreach(var (i,j) in new[]{(0,1),(4,5),(2,5),(5,6),(3,4)})
            Line($"- {Data.Fields[i].Label} и {Data.Fields[j].Label} · r = {Corr(train,i,j):F3}");
        Line("\n### Доля хитов по жанрам\n\nЖанр | Игр | Доля\n---|---:|---:");
        foreach(var g in raw.Skip(1).GroupBy(r=>r[2]).OrderByDescending(g=>g.Average(r=>int.Parse(r[20]))))
            Line($"{(g.Key==""?"Без жанра":g.Key)} | {g.Count()} | {g.Average(r=>int.Parse(r[20])):P1}");
        Line("\n## Выбор модели\n");
        var split=Split(train,5);
        var hold=split[0]; var dev=split.Skip(1).SelectMany(a=>a).ToArray();
        var folds=Split(dev,4);
        Line($"Для подбора взято {dev.Length} строк. Четыре стратифицированных блока, seed 731. Выбор по среднему ROC-AUC. Медианы рассчитаны внутри каждого обучающего блока.");
        Line("\nМодель | 1 | 2 | 3 | 4 | Среднее\n---|---:|---:|---:|---:|---:");
        Config[] configs=[new(1),new(10),new(50),new(150),new(3,2,100),new(5,3,100),new(5,4,120)];
        var results=configs.Select(c=>{
            var scores=folds.Select(f=>{
                var m=Model.Fit(folds.Where(a=>a!=f).SelectMany(a=>a).ToArray(),c);
                return Auc(f,f.Select(g=>m.Predict(g.X)).ToArray());
            }).ToArray();
            Line($"{c} | "+string.Join(" | ",scores.Append(scores.Average()).Select(v=>v.ToString("F5"))));
            return (c,mean:scores.Average());
        }).ToArray();
        var best=results.MaxBy(p=>p.mean).c;
        var model=Model.Fit(dev,best);
        var pred=hold.Select(g=>model.Predict(g.X)).ToArray();
        double auc=Auc(hold,pred);
        Line($"\nБазовый прогноз долей хитов из обучающей части даёт ROC-AUC {Auc(hold,hold.Select(_=>dev.Average(r=>r.Y)).ToArray()):F3}.");
        foreach(double threshold in new[]{0.2,0.5}){
            var pairs=hold.Zip(pred);
            int fp=pairs.Count(p=>p.First.Y==0 && p.Second>=threshold);
            int fn=pairs.Count(p=>p.First.Y==1 && p.Second<threshold);
            Line($"\nПри пороге {threshold} ложных срабатываний {fp}, пропущено хитов {fn} из {hold.Sum(g=>g.Y)}.");
        }
        Line("\nСнижение порога помогает найти больше хитов ценой дополнительных ложных сигналов. Для рейтинга используются вероятности без округления.");
        Line($"\n**{best}**. На отложенных {hold.Length} играх ROC-AUC **{auc:F5}**, Brier score {hold.Select((g,i)=>Math.Pow(g.Y-pred[i],2)).Average():F5}. Для постоянного прогноза 0.2 Brier равен 0.16. Чем меньше Brier, тем точнее вероятности.");
        Line("\n## Важность для выбранной модели\n\nСреднее падение ROC-AUC на отложенной части при пяти перестановках одного поля. Связанные признаки могут заменять друг друга. Малые отрицательные значения возможны из-за шума. Это наблюдаемые связи, причинность не установлена.\n");
        var rng=new Random(321);
        var importance=Data.Fields.Select((f,j)=>{
            double loss=Enumerable.Range(0,5).Average(_=>{
                var shuffled=hold.Select(r=>r.X[j]).ToArray(); rng.Shuffle(shuffled);
                return auc-Auc(hold,hold.Select((r,i)=>{
                    var a=(double[])r.X.Clone(); a[j]=shuffled[i];return model.Predict(a);
                }).ToArray());
            });
            return (f.Label,loss);
        }).OrderByDescending(p=>p.loss);
        foreach(var p in importance) Line($"- {p.Label} · {p.loss:F5}");
        Line("\nИтоговая модель переобучена на всём train. Оценка относится к случайному разбиению, перенос на будущие годы не проверялся. Метки Public и Private Test отсутствуют.");
        var final=Model.Fit(train,best);
        File.WriteAllText("model.json",JsonSerializer.Serialize(final));
        var saved=JsonSerializer.Deserialize<Model>(File.ReadAllText("model.json"))!;
        var probs=test.ToDictionary(r=>r.Id,r=>saved.Predict(r.X));
        if(probs.Values.Any(p=>!double.IsFinite(p)||p<0||p>1)) throw new InvalidDataException();
        File.WriteAllLines("submission.csv",sample.Skip(1).Select(r=>$"{r[0]},{probs[r[0]]:G17}").Prepend("id,target"));
        File.WriteAllText("report.md",report.ToString());
    }
}
