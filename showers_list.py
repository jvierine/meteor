import numpy as n

class iau_showers:
    def find(self,q0,e0,inc0,om0,Om0):
        dist = n.sqrt(100*(self.q-q0)**2.0 + 100*(self.e-e0)**2.0 + (self.inc-inc0)**2.0 + (self.om-om0)**2.0 + (self.Om-Om0)**2.0)
        best_idx=n.nanargmin(dist)
        return(best_idx)

    def __init__(self,verbose=False):
        f=open("streamestablisheddata.txt","r")
        for i in range(73):
            f.readline()
        ls = f.readlines()
        name = []
        code = []        
        a = []
        q = []
        e = []
        om = []
        Om = []
        inc = []        
        
        for l in ls:
            p=l.split("|")
#            print(p[25])
 #           print(p[25].find("Brown"))
 
            if p[25].find("Brown") > 0:# or p[25].find("Jenniskens") > 0:
 #               print("%s %s a %s q %s e %s om %s Om %s inc %s"%(p[3],p[4],p[13],p[14],p[15],p[16],p[17],p[18]))
                if p[4] not in name:
                    name.append(p[4])
                    code.append(p[3])
                    try:
                        a.append(float(p[13].strip(r'"')))
                    except:
                        a.append(n.nan)
                    try:
                        q.append(float(p[14].strip(r'"')))
                    except:
                        q.append(n.nan)
                    try:
                        et=float(p[15].strip(r'"'))
                        if et>1.0:
                            et=1.0
                        e.append(et)
                    except:
                        e.append(n.nan)
                    try:
                        om.append(float(p[16].strip(r'"')))
                    except:
                        om.append(n.nan)
                    try:
                        Om.append(float(p[17].strip(r'"')))
                    except:
                        Om.append(n.nan)
                    try:
                        inc.append(float(p[18].strip(r'"')))
                    except:
                        inc.append(n.nan)
        self.a=n.array(a)
        self.q=n.array(q)
        self.e=n.array(e)
        self.om=n.array(om)
        self.Om=n.array(Om)
        self.inc=n.array(inc)
        idx=n.argsort(self.Om)
        self.code=code
        self.name=name

        if verbose:
            for i in idx:
                print("%s %s a %1.2f e %1.2f q %1.2f i %1.1f om %1.1f Om %1.1f"%(self.code[i],self.name[i],self.a[i],self.e[i],self.q[i],self.inc[i],self.om[i],self.Om[i]))



        f.close()


showers=[
    {"short_name":"NOO",
     "long_name":"November Orionids",
     "slon":-155.75,
     "slat":-6.8,
     "angular_radius":3,
     "vg":44.0,
     "vel_dist":4.0,
     "pubs":[
         {"author":"SonotaCo, 2009",
          "slon":249.2},
         {"author":"Brown et.al., 2010",
          "slon":246},
         {"author":"Jenniskens et.al., 2016",
          "slon":247},
         
     ]
     },
    {"short_name":"GEM",
     "long_name":"Geminids",
     "slon":-151.8,
     "slat":12.47,
     "angular_radius":3,
     "vg":35.8,
     "vel_dist":4.0,
     "pubs":[
         {"author":"Brown et.al., 2010",
          "slon":261.0},
         {"author":"Jenniskens et.al., 2016",
          "slon":262.0},
     ]
     },
    {"short_name":"PER",
     "long_name":"Perseids",
     "slon":282.41  ,
     "slat":37.59,
     "angular_radius":3,
     "vg":60.0,
     "vel_dist":4.0,
     "pubs":[
         {"author":"Brown et.al., 2008",
          "slon":139.5},
     ]
     }
]


if __name__ == "__main__":
    s=iau_showers(verbose=True)

#ax1.axvline(261.0,label="Brown et.al., 2010",color="C2") # Brown et.al., 2010
 #   ax1.axvline(262.0,label="Jenniskens et.al., 2016",color="C3") # Jenniskens 2016
