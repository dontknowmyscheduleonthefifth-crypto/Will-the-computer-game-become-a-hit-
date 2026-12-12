using System.Globalization;
using System.Text.Json;
CultureInfo.DefaultThreadCurrentCulture=CultureInfo.InvariantCulture;
if(args is ["train"]){Training.Run();return;}
var model=JsonSerializer.Deserialize<Model>(File.ReadAllText("model.json"))!;
if(args is ["check"]){Check.Run(model);return;}
var builder=WebApplication.CreateBuilder(args);
var app=builder.Build();
app.UseDefaultFiles();
app.UseStaticFiles();
app.MapGet("/fields",()=>Data.Fields);
app.MapPost("/predict",(Dictionary<string,JsonElement> input)=>{
    var x=new double[Data.Fields.Length];
    foreach(var key in input.Keys)
        if(!Data.Fields.Any(f=>f.Key==key)) return Results.BadRequest(new {error=$"Неизвестное поле {key}"});
    for(int i=0;i<x.Length;i++){
        var f=Data.Fields[i];
        string? value=input.TryGetValue(f.Key,out var v)?v.ToString():null;
        x[i]=Data.Parse(f,value);
        if(!string.IsNullOrWhiteSpace(value)&&double.IsNaN(x[i]))
            return Results.BadRequest(new {error=$"Проверьте поле «{f.Label}»"});
    }
    if(x.All(double.IsNaN)) return Results.BadRequest(new {error="Укажите хотя бы один параметр"});
    return Results.Ok(new {target=model.Predict(x)});
});
app.Run();
