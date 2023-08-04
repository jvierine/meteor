import maarsy_config as mc
import matplotlib.pyplot as plt


x,y=mc.antenna_pos()

for i in range(len(x)):
    plt.plot(x[i],y[i],"o")
    plt.text(x[i],y[i],"%s"%(i))
plt.show()
