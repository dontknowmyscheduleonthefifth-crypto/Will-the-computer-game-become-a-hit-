using Microsoft.VisualBasic.FileIO;
using System.Globalization;

record Field(int Index,string Key,string Label,double Min=0,double Max=1,string[]? Options=null,bool Integer=true);
record Game(string Id,double[] X,int Y);
static class Data
{
    public static readonly Field[] Fields = [
        new(12,"wishlist","Список желаемого, тыс.",0,10000,null,false),
        new(13,"views","Просмотры трейлера, тыс.",0,100000,null,false),
        new(6,"price","Цена, $",0,500,null,false),
        new(10,"languages","Языки",1,100),
        new(4,"indie","Инди"),
        new(5,"team","Размер команды",1,5000),
        new(11,"size","Размер, ГБ",0.01,1000,null,false),
        new(3,"year","Год выпуска",2000,2035),
        new(7,"multiplayer","Мультиплеер"),
        new(8,"early","Ранний доступ"),
        new(9,"controller","Контроллер"),
        new(16,"age","Возрастное ограничение",0,21),
        new(2,"genre","Жанр",Options:"Action Adventure Horror Platformer Puzzle Racing RPG Shooter Simulation Sports Strategy Survival".Split()),
        new(15,"engine","Движок",Options:["Unity","Unreal Engine","Custom engine","GameMaker","Other","Godot"])
    ];
    public static double Parse(Field f,string? s)
    {
        if(string.IsNullOrWhiteSpace(s)) return double.NaN;
        if(f.Options is {} options) {
            int index=Array.FindIndex(options,x=>x.Equals(s,StringComparison.OrdinalIgnoreCase));
            return index<0 ? double.NaN : index;
        }
        return double.TryParse(s,NumberStyles.Float,CultureInfo.InvariantCulture,out double v)
            && v>=f.Min && v<=f.Max && (!f.Integer || v==Math.Truncate(v)) ? v : double.NaN;
    }
    public static string[][] Read(string path)
    {
        using var csv=new TextFieldParser(path);
        csv.SetDelimiters(",");
        var rows=new List<string[]>();
        while(!csv.EndOfData) rows.Add(csv.ReadFields()!);
        if(rows.Any(r=>r.Length!=rows[0].Length)) throw new InvalidDataException(path);
        return rows.ToArray();
    }
    public static Game[] Games(string[][] rows,bool train) => rows.Skip(1).Select(r=>
        new Game(r[0],Fields.Select(f=>Parse(f,r[f.Index])).ToArray(),
        train ? r[20] switch {"0"=>0,"1"=>1,_=>throw new InvalidDataException()} : -1)).ToArray();
}
record Encoder(double[] Median)
{
    public static Encoder Fit(Game[] games) => new(Enumerable.Range(0,12).Select(i=>{
        var v=games.Select(g=>g.X[i]).Where(double.IsFinite).Order().ToArray();
        return v[v.Length/2];
    }).ToArray());

    public double[] Encode(double[] x)
    {
        double V(int i)=>double.IsNaN(x[i])?Median[i]:x[i];
        double w=Math.Log((V(0)+1)/14), t=Math.Log((V(1)+1)/40);
        double p=V(2)/25, l=V(3)/8;
        var a=new List<double>{1,w,t,p,l,V(4),Math.Log(V(5)/20),Math.Log(V(6)/3),
            (V(7)-2020)/5,V(8),V(9),V(10),V(11)/12,V(2)==0?1:0,
            Math.Log(1+V(2)),Math.Max(0,w),Math.Max(0,t),Math.Max(0,l-1),
            double.IsNaN(x[0])?t:0,double.IsNaN(x[1])?w:0};
        for(int i=0;i<x.Length;i++){
            a.Add(double.IsNaN(x[i])?1:0);
            if(Data.Fields[i].Options is {} options)
                for(int j=0;j<options.Length;j++) a.Add(x[i]==j?1:0);
        }
        return a.ToArray();
    }
}
