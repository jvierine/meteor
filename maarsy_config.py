import scipy.constants as c
import numpy as n
import re
import matplotlib.pyplot as plt
import scipy.signal as ss
import scipy.interpolate as sint
import os
import configparser
from optparse import OptionParser


parser = OptionParser()
parser.add_option("-d","--data_path",dest="data_path",help="data_path",default="/data1/geminids/maarsy/GEMINIDS")
parser.add_option("-o","--output_path",dest="output_path",help="output_path",default=None)
parser.add_option("-f","--file",dest="fname",help="data file to parse",default=None)
parser.add_option("-i","--interactive",dest="interactive",help="show plots",action="store_true")
parser.add_option("-r","--reanalyze",dest="reanalyze",help="redo analysis",action="store_true")
parser.add_option("-v","--verbose",dest="verbose",help="show diagnostic output",action="store_true")
parser.add_option("--hex-center-anemone",
                  "--hex-center-anemony",
                  dest="hex_center_anemone",
                  help="center anemone imaging search window using hexagon angle estimates",
                  action="store_true",
                  default=False)
parser.add_option("--fit-restarts",
                  dest="fit_restarts",
                  help="number of extra trajectory-fit starting points to try in msis_trajectory.py",
                  type="int",
                  default=8)
parser.add_option("-c","--config_file",dest="config_fname",help="config file",default=None)
(opts,args)=parser.parse_args()

has_cfg_file=False
if opts.config_fname != None:
    print("reading config file")
    cp=configparser.ConfigParser()
    cp.read(opts.config_fname)
    has_cfg_file = "radar" in cp

    
if opts.fname != None:
    print(opts.fname)

os.system("mkdir -p %s"%(opts.output_path))

data_path=opts.data_path


if has_cfg_file and "data_path" in cp["radar"]:
    data_path = str(cp["radar"]["data_path"])
print("# %s"%(data_path))

if opts.output_path == None:
    opts.output_path=data_path

sigma_u=150.0
if has_cfg_file and "sigma_u" in cp["radar"]:
    sigma_y = float(cp["radar"]["sigma_u"])

if has_cfg_file and "reanalyze" in cp["radar"]:
    print("reanalyze:")
    print(cp["radar"]["reanalyze"])
    opts.reanalyze = cp["radar"]["reanalyze"].lower() == "true"
    print(opts.reanalyze)

if has_cfg_file and "verbose" in cp["radar"]:
    opts.verbose = cp["radar"]["verbose"].lower() == "true"


coords={"lat":69.29836217360676,
        "lon":16.04139069818655,
        "alt":1.0}

ipp=1e-3
txlen=16

fftfactor=32
# smallest allowable doppler shift
min_doppler=5e3

# for high resolution range estimation, interpolate this much
interp=4

incoh_dec=4
if has_cfg_file and "incoh_dec" in cp["radar"]:
    incoh_dec = int(cp["radar"]["incoh_dec"])


if has_cfg_file and "interp" in cp["radar"]:
    interp=int(cp["radar"]["interp"])

def get_codes(interp=0,plot_filtered_code=False):
    """
    16-bit complementary code pair used at MAARSY
    Possibly interpolate the code if interp>1
    when interpolating, the code will be low pass filtered and 
    shifted by interp samples forward to take into account 
    the filter impulse response.
    see with plot_filtered_code=True
    """
    if interp==0:
        interp=code_interp

    
    code_strings=["1000110110000010","0100000101001110"]
    codes=[]
    code=[]
    for i in range(16):
        a=int(code_strings[0][i])
        if(a == 0):
            a=-1.0
        else:
            a=1.0
        code.append(a)
    code=n.array(code,dtype=n.complex64)
    codes.append(code)
    code=[]
    for i in range(16):
        a=int(code_strings[1][i])
        if(a == 0):
            a=-1.0
        else:
            a=1.0
        code.append(a)
    code=n.array(code,dtype=n.complex64)        
    codes.append(code)

    code_len=len(code)
    
    if interp > 1:
        # length of new code
        N=interp*len(code)
        
        # cutoff frequency
        omega_c = 2*(n.pi/interp)
        m = n.arange(N)-N/2.0 + 1e-6

        # impulse response of LPF
        lpf = (n.sin(omega_c*m)/m)*ss.hann(len(m))
        #plt.plot(lpf)
        #plt.show()
        LPF=n.fft.fft(lpf,N)
        interpolated_codes=[]
        for c in codes:
            interpolated_code=n.zeros(N,dtype=n.complex64)
            for i in range(len(c)):
                interpolated_code[(i*interp):(i*interp+interp)]=c[i]
#            interpolated_code2=n.roll(n.fft.ifft(n.fft.fft(interpolated_code)*LPF),-int(N/2))
            interpolated_code2=interpolated_code
 #           interpolated_code2=n.roll(n.fft.ifft(n.fft.fft(interpolated_code)*LPF),-int(N/2))            
            if plot_filtered_code:
                plt.plot(interpolated_code.real,".")
                plt.plot(interpolated_code2.real,".")            
                plt.show()
            interpolated_codes.append(interpolated_code2)
        codes=interpolated_codes
    return(codes)


def read_ud3(fname="GEMINIDS/20221212_023647112_event.ud3",interp=1):
#    print("interp %d"%(interp))
    print("reading %s"%(fname))
    fsize=os.path.getsize(fname)
    if fsize < 100:
        print("file size too small. probably a broken file %s"%(fname))
        return([],[])
    f=open(fname,"rb")
    l=f.readline()
    cont=True
    M_DATAPOINTS=0
    M_GATES=0
    GATES=0    
    M_RANGE=0.0
    RANGE=0.0
    M_TIMEOFFSET=0
    M_RESOLUTION=300
    mode_tag=""
    t0=0
    while cont:
#        print(l[0:5])
#        if len(l[0:5]) == 0:
 #           cont=False
  #          print("problem with data file %s"%(fname))
   #         return([],[])
#            exit(0)
        #        print(l[0:5])
        if l[0:5]==b'DATA ':
            print("data tag found")
            cont=False
            t0=int(l[5:16])
        if l[0:5] != b'DATA ':
            if l[0:7] == b'M_GATES':                # number of range-gates
                M_GATES=int(l[8:11])
            if l[0:5] == b'GATES':                # number of range-gates
                GATES=int(l[6:9])
            
            if l[0:7] == b'M_RANGE':                # this is the minimum range, I assume
                M_RANGE=int(l[8:14])
            if l[0:6] == b'EXPTAG':                # this is the minimum range, I assume
                mode_tag=str(l[7:14].decode("utf-8"))
                print(mode_tag)
                print(mode_tag=="meso017")                
                
            if l[0:12] == b'M_RESOLUTION':                # this is the round-trip range-gating (assuming c=3e8)
                M_RESOLUTION=int(l[12:16])
                print("m_resolution=%d"%(M_RESOLUTION))
                
            if l[0:6] == b'RANGE ':                   # this is the minimum range, I assume
                print(l)
                RANGE=int(l[6:])
                print(RANGE)

            if l[0:12] == b'M_DATAPOINTS':
                M_DATAPOINTS=int(l[13:17])
            if l[0:12] == b'M_TIMEOFFSET':
                M_TIMEOFFSET=float(l[13:24])        # this I assume to be the time offset at the beginning of the file in unix seconds

        if cont:
            l=f.readline()[:-1]

    print("reading binary")
    z=n.fromfile(f,dtype=n.int16)
    
    z2=n.array(z[0:len(z):2]+z[1:len(z):2]*1j,dtype=n.complex64)
    if (M_GATES == 0) or (M_GATES > GATES):
        M_GATES = GATES
        M_DATAPOINTS=int(len(z2)/16/M_GATES/2)        
    if M_RANGE == 0:
        M_RANGE = RANGE
#    if M_DATAPOINTS==0:
 #       M_DATAPOINTS=int(len(z2)/16/M_GATES/2)
  #      print(M_DATAPOINTS)
    
    z2.shape=(M_DATAPOINTS*2,M_GATES,16)

    # phase cal
    # don't do phase cal here! do it while imaging.
    #for i in range(16):
    #    z2[:,:,i]=z2[:,:,i]*n.exp(1j*phases_rad[i])



    f.close()
    if interp == 1:
        return(z2,{"m_range":M_RANGE,"t0":t0+M_TIMEOFFSET, "m_gates":M_GATES, "m_resolution":M_RESOLUTION, "mode_tag":mode_tag})
   
   
    z3 = n.zeros([z2.shape[0],z2.shape[1]*interp,z2.shape[2]],dtype=n.complex64)

    # for all time steps, interpolate all channels in range direction
    tidx0=n.arange(z2.shape[1],dtype=n.float32)+0.5
    tidx0[0]=0
    tidx0[1]=z2.shape[1]+1
    tidx1=n.arange(interp*z2.shape[1],dtype=n.float32)/interp + 0.5/interp
    for i in range(z2.shape[0]):
        for j in range(z2.shape[2]):
            zf=sint.interp1d(tidx0,z2[i,:,j])
            z3[i,:,j]=zf(tidx1)
        
#    print(len(z))
#    print(M_DATAPOINTS)
 #   print(M_GATES)
  #  print(M_DATAPOINTS*2*M_GATES*2*16)
#    z.shape=(16,2,M_DATAPOINTS*2,M_GATES) not this
#    z.shape=(M_DATAPOINTS*2,16,2,M_GATES) not this
#    z.shape=(M_DATAPOINTS*2,M_GATES,16,2) not this
   # z2.shape=(M_DATAPOINTS*2,M_GATES,16)# not this
    if False:
        plt.pcolormesh(n.transpose(n.imag(z3[:,:,0])))
        plt.colorbar()
        plt.show()
 
    return(z3,{"m_range":M_RANGE,"t0":t0+M_TIMEOFFSET,"m_gates":M_GATES,"m_resolution":M_RESOLUTION})

def antenna_pos():
    ant_str="0.00 0.00 28.00 15.00 28.00 75.00 28.00 135.00 28.00 195.00 28.00 255.00 28.00 315.00 0.00 0.00 38.16 9.79 28.00 96.79 31.75 115.89 28.00 216.79 36.66 265.89 67.01 137.89 10.58 295.89 38.16 102.00"
    aa=n.array(ant_str.split(" "),dtype=n.float64)
    radius=aa[0:32:2]
    angle=n.pi*aa[1:32:2]/180.0

    # x is east-west
    x=radius*n.sin(angle)
    # y is north-south
    y=radius*n.cos(angle)

    return(x,y)



def is_aliased(z,codes):
    """
    Detect if echo is range aliased or not.
    Use the full antenna channel (0) only
    """
    # self correlations
    C=n.zeros([z.shape[0],z.shape[1],2],dtype=n.float64)
    for i in range(int(z.shape[0]/2)):
        # not aliased. 
        cc0=n.fft.ifft(n.fft.fft(z[2*i,:,0],z.shape[1])*n.conj(n.fft.fft(codes[0],z.shape[1])))
        C[2*i,:,0]=n.real(cc0*n.conj(cc0))
        cc0=n.fft.ifft(n.fft.fft(z[2*i+1,:,0],z.shape[1])*n.conj(n.fft.fft(codes[1],z.shape[1])))
        C[2*i+1,:,0]=n.real(cc0*n.conj(cc0))
        
        # range aliased
        cc0=n.fft.ifft(n.fft.fft(z[2*i,:,0],z.shape[1])*n.conj(n.fft.fft(codes[1],z.shape[1])))
        C[2*i,:,1]=n.real(cc0*n.conj(cc0))
        cc0=n.fft.ifft(n.fft.fft(z[2*i+1,:,0],z.shape[1])*n.conj(n.fft.fft(codes[0],z.shape[1])))
        C[2*i+1,:,1]=n.real(cc0*n.conj(cc0))

    # extract range gate with maximum power for each time step
    # this leaves pwr0 and pwr1 as power as a function of time
    pwr0=n.max(C[:,:,0],axis=1)
    pwr1=n.max(C[:,:,1],axis=1)  

    aliased=False
    if n.sum(pwr1) > n.sum(pwr0):
        aliased=True
    return(aliased)


    

#
# From Toralf
#
#Phases CasA Observations 
#Ant - No. of data - Median Phase /degr - Standard Dev /degr - Median Phase /rad - Standard Dev /rad   
#433 3338 160.706296 10.366737 2.804854 0.180934 
#A 3338 17.715985 22.439305 0.309202 0.391640 
#B 3338 5.499101 12.702822 0.095977 0.221706 
#C 3338 0.000000 0.000000 0.000000 0.000000 
#D 3338 -5.865708 8.600339 -0.102376 0.150104 
#E 3338 -12.842389 17.223328 -0.224142 0.300604 
#F 3338 4.229617 26.690570 0.073821 0.465838 
#M 3338 -8.033325 16.044955 -0.140208 0.280037 
#A-07 2051 80.812199 30.860553 1.410439 0.538618 
#B-06 3338 76.720319 11.094380 1.339022 0.193633 
#C-02 3338 82.305434 8.910438 1.436501 0.155516 
#D-06 3338 59.669542 15.508242 1.041430 0.270670 
#E-07 3338 48.753974 26.552948 0.850917 0.463436 
#X-02 3338 108.650792 39.489563 1.896314 0.689223 
#F-09 3338 60.193235 22.292532 1.050570 0.389078 
#B-08 3338 69.198433 18.024550 1.207740 0.314588 
#A-01 1287 123.543139 23.352234 2.156235 0.407573

fradar=53.5e6 # center frequency in Hz

# tbd. sampling rate is file dependent now.
# change this for every file!!!
sampling_rate=0.5e6
if has_cfg_file and "sampling_rate" in cp["radar"]:
    sampling_rate = float(cp["radar"]["sampling_rate"])

code_type="complementary_16_2us"
if has_cfg_file and "code_type" in cp["radar"]:
    code_type=cp["radar"]["code_type"]


code_interp=1
if code_type == "complementary_16_2us":

    bit_length = 2e-6
    code_interp=int(sampling_rate*bit_length)
    txlen=16*code_interp
#    print("we know this code. code_interp=%d"%(code_interp))
    
else:
    print("unknown code %s"%(code_type))
    exit(0)


range_gate = c.c/sampling_rate/2.0 # range-step in meters
lam=c.c/fradar # wavelength in meters
phases_deg=n.array([160.706296, # 433   
                    17.715985,  # A    
                    5.499101,   # B    
                    0,          # C
                    -5.865708,  # D
                    -12.842389, # E
                    4.229617,   # F
                    -8.033325,  # M
                    123.543139, # A-01
                    76.720319,  # B-06   9
                    82.305434+18,  # C-02  10
                    59.669542,  # D-06  11
                    48.753974,  # E-07  12
                    108.650792, # X-02  13
                    60.193235,  # F-09  14
                    69.198433+7   # B08   15
                    ],dtype=n.float64)

phases_rad=n.pi*phases_deg/180.0

# calculate these baselines
pairs=[(9,15),   # 0
       (9,10),   # 1
       (10,15),  # 2
       (7,1),    # 3
       (4,7),    # 4
       (6,5),    # 5
       (2,3),    # 6
       (7,2),    # 7
       (6,1),    # 8
       (5,7),    # 9
       (4,3),    # 10
       (7,3),    # 11
       (1,2),    # 12
       (6,7),    # 13
       (5,4),    # 14
       (6,2),    # 15
       (2,4),    # 16
       (4,6),    # 17
       (1,3),    # 18
       (3,5),    # 19
       (5,1),    # 20
       (1,4),    # 21
       (6,3),    # 22
       (5,2)     # 23
       ]

# calculate doppler shifts for these
doppler_pairs=[(0,0)]

#doppler_pairs=[(0,0),
 #              (6,3),
  #             (1,4),
   #            (2,5)]


# low res modules
#pairs_lr=[(9,15),(9,10),(10,15)]
#weights_lr=[1,1,1]

#other_weight=4.0
#weights=[other_weight/4, other_weight/4, other_weight/4.0, other_weight/4, # 2-8 alignment
 #        other_weight/4, other_weight/4, other_weight/4.0, other_weight/4, # 8-3 alignment
  #       other_weight/4, other_weight/4, other_weight/4.0, other_weight/4] # 8-4 alignment         


def get_beam_pattern(fname="cal/maarsy_antenna_02.txt"):
    f=open(fname,"r")
    G=n.zeros([201,201])
    ri=0
    u=n.zeros(201)
    for l in f.readlines():
#        print(re.split('[\t ]+',l.strip()))
        arr=re.split('[\t ]+',l.strip())
        if arr[0] == 'Dcosx/Dcosy':
            u=n.array(arr[1:len(arr)],dtype=n.float32)
        elif len(arr) == 202 and arr[0] != 'Dcosx/Dcosy':
            row=n.array(arr,dtype=n.float32)
            G[ri,:]=row[1:len(row)]
            ri+=1
    G[G<1e-3]=1e-4
    f.close()
    angles=180.0*(n.pi/2.0-n.arccos(u))/n.pi
    return(u,G)
#    plt.pcolormesh(u,u,10.0*n.log10(G))
 #   plt.colorbar()
 #   plt.show()
  
def get_beam_pattern_hexagon():
    return(get_beam_pattern(fname="cal/maarsy_antenna_02.txt"))
def get_beam_pattern_full():
    return(get_beam_pattern(fname="cal/maarsy_antenna_00.txt"))

def get_beam_pattern_func_full():
    u,g=get_beam_pattern_full()
    interpolator = sint.RegularGridInterpolator((u,u),
                                                g,
                                                bounds_error=False,
                                                fill_value=1e-4)

    def gain_func(east, north):
        east_arr = n.atleast_1d(n.asarray(east, dtype=n.float64))
        north_arr = n.atleast_1d(n.asarray(north, dtype=n.float64))

        east_grid, north_grid = n.meshgrid(east_arr, north_arr, indexing="xy")
        points = n.column_stack((east_grid.ravel(), north_grid.ravel()))
        values = interpolator(points).reshape(north_grid.shape)

        # Keep scalar calls compatible with the old interp2d return shape.
        if n.ndim(east) == 0 and n.ndim(north) == 0:
            return values.ravel()
        return values

    return(gain_func)

gain_func=get_beam_pattern_func_full()

def get_beam_pattern_anemone():
    return(get_beam_pattern(fname="cal/maarsy_antenna_01.txt"))


def plot_beam_patterns():    
    # null at 0.6, unambiguous up to 0.3
    u_h, g_h=get_beam_pattern_hexagon()
    # null at 0.23 unambiguous up to 0.1
    u_a, g_a=get_beam_pattern_anemone()
    u_f = n.linspace(-1.0, 1.0, 800)
    gain_f = get_beam_pattern_func_full()
    g_f = gain_f(u_f, u_f)
    fig=plt.figure(figsize=(12,4))
    plt.subplot(131)
    plt.pcolormesh(u_h,u_h,10.0*n.log10(g_h))
    plt.xlabel("East-West")
    plt.ylabel("North-South")
    plt.title("Hexagon")    
    plt.subplot(132)
    plt.pcolormesh(u_a,u_a,10.0*n.log10(g_a))
    plt.xlabel("East-West")
    plt.ylabel("North-South")
    plt.title("Anemone")    
    plt.subplot(133)
    plt.pcolormesh(u_f,u_f,10.0*n.log10(g_f), shading="auto")
    plt.xlabel("East-West")
    plt.ylabel("North-South")    
    plt.title("Full array")
    plt.tight_layout()
    plt.show()
    

def plot_beam_patterns_point(offset=0.0):    
    u_f = n.linspace(-1.0, 1.0, 800)
    v_f=n.repeat(offset,800)
    gain_f = get_beam_pattern_func_full()
    g_f = gain_f(u_f, u_f)
    g2=[]
    for i in range(len(u_f)):
        g2.append(gain_f(u_f[i], v_f[i]))

    fig=plt.figure(figsize=(12,4))
 
    plt.subplot(121)
    plt.plot(u_f,g2)
#    plt.show()

    plt.subplot(122)
 
#    gain_f(n.linspace(-))
    plt.pcolormesh(u_f,u_f,10.0*n.log10(g_f), shading="auto")
    plt.axhline(offset)
    plt.xlabel("East-West")
    plt.ylabel("North-South")    
    plt.title("Full array")
    plt.tight_layout()
    plt.show()


def rcs_to_snr(rcs,dist):
    rx_bandwidth=0.5e6
    n_bits=16.0
    P_tx=800e3
    gain = 10**3.35
    G_tx = gain
    G_rx = gain
    T_sys=5000.0

    snr = rcs/(( (dist**4.0) * (4.0*n.pi)**3.0 * c.k * T_sys * (rx_bandwidth/n_bits) )/(P_tx * G_tx * G_rx * lam**2.0))
    return(snr)

def estimate_rcs(east,north,dist,snr):
    rx_bandwidth=0.5e6
    n_bits=16.0
    P_tx=800e3
    gains = []
    for i in range(len(east)):
        g=gain_func(east[i],north[i])[0]*10**3.35
        gains.append(g)
    gains=n.array(gains)
    G_tx = gains
    G_rx = gains

    T_sys=5000.0
    
    #snr = (P_tx * G_tx * G_rx * sigma * lam**2.0)/( (4*n.pi)**3.0 * dist**4.0 * c.k*T_sys*(rx_bandwidth/n_bits) )
    
    sigma = snr * ( (dist**4.0) * (4.0*n.pi)**3.0 * c.k * T_sys * (rx_bandwidth/n_bits) )/(P_tx * G_tx * G_rx * lam**2.0)
    
    return(sigma)

def minimum_rcs():
    dist=n.linspace(60e3,150e3,num=200)
    return(dist,estimate_rcs(n.repeat(0,200),n.repeat(0,200),dist,snr=3.0))

    
if __name__ == "__main__":
    d=read_ud3(fname="/mnt/data/juha/maarsy/2016/02/20160201_235536906_event.ud3",interp=1)
    d=read_ud3(fname="/mnt/data/juha/maarsy/2016/06/20160601_235721230_event.ud3",interp=1)
#    codes=get_codes()
 #   print(codes)
  #  print(len(codes[0]))
#    plot_beam_patterns()
