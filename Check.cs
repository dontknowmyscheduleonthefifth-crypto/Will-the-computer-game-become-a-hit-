static class Check
{
    public static void Run(Model model){
        var test=Data.Games(Data.Read("data/test.csv"),false);
        var sample=Data.Read(Directory.GetFiles("data","sample_submission*.csv").Single());
        var sub=Data.Read("submission.csv");
        if(!sub[0].SequenceEqual(new[]{"id","target"}) || !sample[0].SequenceEqual(sub[0])
            || !sample.Select(r=>r[0]).SequenceEqual(sub.Select(r=>r[0]))
            || sub.Length!=test.Length+1) throw new InvalidDataException("CSV format");
        var values=sub.Skip(1).ToDictionary(r=>r[0],r=>double.Parse(r[1]));
        foreach(var g in test){
            double p=values[g.Id];
            if(!(p>=0 && p<=1 && Math.Abs(model.Predict(g.X)-p)<1e-12))
                throw new InvalidDataException(g.Id);
        }
        Game[] pair=[new("a",[],0),new("b",[],1)];
        if(Training.Auc(pair,[0,1])!=1 || Training.Auc(pair,[1,0])!=0 || Training.Auc(pair,[1,1])!=0.5)
            throw new InvalidOperationException("ROC-AUC");
        Console.WriteLine($"OK · ROC-AUC, CSV, {test.Length} прогнозов");
    }
}
