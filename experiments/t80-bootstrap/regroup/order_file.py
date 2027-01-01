# order_file.py NET.mcn OUT.order16 ORDER (MCNET2 and MCNET4): a print of the layer-2 weights (as print_of in mcnet.rs), then the units as u16
import struct,sys,array
d=open(sys.argv[1],'rb').read(); st,heads,h1,h2=struct.unpack('<4I',d[8:24]); st=[1,6,18][st]
off={b'2':24,b'4':48}[d[5:6]]+4*((768*st+4)*h1+h1); w=array.array('I'); w.frombytes(d[off:off+4*h1*h2]); h=0xcbf29ce484222325
for x in w: h=((h^x)*0x100000001b3)&0xffffffffffffffff
o=open(sys.argv[2],'rb').read(); assert sorted(array.array('H',o))==list(range(h1))
open(sys.argv[3],'wb').write(struct.pack('<Q',h)+o); print(hex(h),h1,h2)
