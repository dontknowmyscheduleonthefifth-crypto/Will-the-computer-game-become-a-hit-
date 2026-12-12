record Node(double Value,int Feature=0,double Cut=0,Node? Left=null,Node? Right=null)
{
    public double Score(double[] x)=>Left==null?Value:(x[Feature]<=Cut?Left:Right!).Score(x);
}
record Config(double Lambda,int Depth=0,int Trees=0,double Rate=0.09)
{
    public override string ToString()=>Depth==0?$"Логит λ={Lambda}":$"Бустинг depth={Depth}, N={Trees}, λ={Lambda}, η={Rate}";
}
record Model(Encoder Encoder,double[] Weights,Node[] Trees)
{
    static double Sigmoid(double z)=>1/(1+Math.Exp(-z));
    static double Dot(double[] x,double[] w){
        double z=0;
        for(int i=0;i<w.Length;i++) z+=x[i]*w[i];
        return z;
    }
    public double Predict(double[] input){
        var x=Encoder.Encode(input);
        return Sigmoid(Dot(x,Weights)+Trees.Sum(tree=>tree.Score(x)));
    }
    public static Model Fit(Game[] rows,Config c){
        var enc=Encoder.Fit(rows);
        var x=rows.Select(r=>enc.Encode(r.X)).ToArray();
        var y=rows.Select(r=>r.Y).ToArray();
        if(c.Depth==0) return new(enc,Logistic(x,y,c.Lambda),[]);
        double intercept=Math.Log(y.Average()/(1-y.Average()));
        return new(enc,[intercept],Boost(x,y,c,intercept));
    }

    // Newton iterations with an unpenalized intercept. Positive ridge makes the Hessian invertible.
    static double[] Logistic(double[][] x,int[] y,double lambda){
        int n=x[0].Length;
        var w=new double[n];
        for(int step=0;step<30;step++){
            var h=Enumerable.Range(0,n).Select(_=>new double[n]).ToArray();
            var g=new double[n];
            for(int k=0;k<x.Length;k++){
                var a=x[k];
                double p=Sigmoid(Dot(a,w));
                for(int i=0;i<n;i++){
                    if(a[i]==0) continue;
                    g[i]+=a[i]*(y[k]-p);
                    double d=a[i]*p*(1-p);
                    for(int j=0;j<=i;j++) h[i][j]+=d*a[j];
                }
            }
            for(int i=0;i<n;i++){
                if(i>0){h[i][i]+=lambda; g[i]-=lambda*w[i];}
                for(int j=0;j<i;j++) h[j][i]=h[i][j];
            }
            for(int i=0;i<n;i++)
                for(int j=i+1;j<n;j++){
                    double ratio=h[j][i]/h[i][i];
                    for(int q=i;q<n;q++) h[j][q]-=ratio*h[i][q];
                    g[j]-=ratio*g[i];
                }
            for(int i=n-1;i>=0;i--){
                for(int j=i+1;j<n;j++) g[i]-=h[i][j]*g[j];
                g[i]/=h[i][i];
                w[i]+=g[i];
            }
            if(g.Max(v=>Math.Abs(v))<1e-7) break;
        }
        return w;
    }

    // Quantile histograms and Newton leaf values for binary log loss.
    static Node[] Boost(double[][] x,int[] y,Config c,double intercept){
        int n=y.Length;
        var ids=Enumerable.Range(0,n).ToArray();
        var cuts=Enumerable.Range(0,x[0].Length).Select(j=>{
            var sorted=x.Select(a=>a[j]).Order().ToArray();
            return Enumerable.Range(1,63).Select(i=>sorted[n*i/64]).Append(sorted[0]).Distinct().Order().ToArray();
        }).ToArray();
        var bins=cuts.Select((edges,j)=>x.Select(a=>{
            int b=Array.BinarySearch(edges,a[j]);
            return b<0?~b:b;
        }).ToArray()).ToArray();
        var scores=Enumerable.Repeat(intercept,n).ToArray();
        var grad=new double[n]; var hess=new double[n];
        double Gain(double g,double h)=>g*g/(h+c.Lambda);
        Node Grow(int[] subset,int depth){
            double g=0,h=0;
            foreach(int i in subset){g+=grad[i]; h+=hess[i];}
            double best=Gain(g,h)+0.01,cut=0;
            int feature=-1;
            if(depth>0 && subset.Length>=60){
                var gs=new double[65]; var hs=new double[65]; var counts=new int[65];
                for(int j=1;j<bins.Length;j++){
                    Array.Clear(gs); Array.Clear(hs); Array.Clear(counts);
                    var column=bins[j];
                    foreach(int i in subset){
                        int b=column[i]; gs[b]+=grad[i]; hs[b]+=hess[i]; counts[b]++;
                    }
                    double gl=0,hl=0; int left=0;
                    for(int b=0;b<cuts[j].Length;b++){
                        gl+=gs[b]; hl+=hs[b]; left+=counts[b];
                        if(left<30 || subset.Length-left<30) continue;
                        double gain=Gain(gl,hl)+Gain(g-gl,h-hl);
                        if(gain>best){best=gain; feature=j; cut=cuts[j][b];}
                    }
                }
            }
            if(feature<0) return new(c.Rate*g/(h+c.Lambda));
            return new(0,feature,cut,Grow(subset.Where(i=>x[i][feature]<=cut).ToArray(),depth-1),
                Grow(subset.Where(i=>x[i][feature]>cut).ToArray(),depth-1));
        }
        var trees=new Node[c.Trees];
        for(int k=0;k<c.Trees;k++){
            for(int i=0;i<n;i++){
                double p=Sigmoid(scores[i]); grad[i]=y[i]-p; hess[i]=p*(1-p);
            }
            trees[k]=Grow(ids,c.Depth);
            for(int i=0;i<n;i++) scores[i]+=trees[k].Score(x[i]);
        }
        return trees;
    }
}
