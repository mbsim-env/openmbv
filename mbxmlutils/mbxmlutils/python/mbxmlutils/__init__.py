"""MBXMLUtils preprocessor helper functions"""

import os
import numpy



# INTERNAL FUNCTION
# wrap math or sympy functions: if all args are int or float use math else use sympy
# (we try to avoid importing sympy whenever possible since sympy has a quite significant load time)
class _MathOrSympy:
  def __init__(self, *t):
    self.useMath=all(map(lambda x: not hasattr(x, "free_symbols") or (hasattr(x, "free_symbols") and len(x.free_symbols)==0), t))
  def Min(self, *x):
    if self.useMath:
      return min(*x)
    else:
      import sympy
      return sympy.Min
  def Max(self, *x):
    if self.useMath:
      return max(*x)
    else:
      import sympy
      return sympy.Max
  def Abs(self, *x):
    if self.useMath:
      return abs(*x)
    else:
      import sympy
      return sympy.Abs
  def __getattr__(self, attr):
    if self.useMath:
      import math
      return getattr(math, attr)
    else:
      import sympy
      return getattr(sympy, attr)

# INTERNAL FUNCTION
# convert the scalar x to float values if possible
def _convertScalar(x):
  if not hasattr(x, "free_symbols") or (hasattr(x, "free_symbols") and len(x.free_symbols)==0):
    return float(x)
  else:
    return x

# INTERNAL FUNCTION
# convert all elements of the matrix, vector or scalar x to float values if possible
def _convert(x):
  if hasattr(x, '__len__'):
    return numpy.array([_convert(xi) for xi in x])
  else:
    return _convertScalar(x)

def _getEvalDLL():
  # load the libmbxmlutils.so ones
  if _getEvalDLL.dll is None:
    import ctypes
    import sys
    if sys.platform.startswith('linux'):
      _getEvalDLL.dll=ctypes.cdll.LoadLibrary("libmbxmlutils.so.0")
    else:
      _getEvalDLL.dll=ctypes.cdll.LoadLibrary("libmbxmlutils-0")
  return _getEvalDLL.dll
_getEvalDLL.dll=None

def _getPyEvalDLL():
  # load the libmbxmlutils-eval-python-runtime.so ones
  if _getPyEvalDLL.dll is None:
    import ctypes
    import sys
    if sys.platform.startswith('linux'):
      _getPyEvalDLL.dll=ctypes.cdll.LoadLibrary("libmbxmlutils-eval-python-runtime.so")
    else:
      _getPyEvalDLL.dll=ctypes.cdll.LoadLibrary("libmbxmlutils-eval-python-runtime")
  return _getPyEvalDLL.dll
_getPyEvalDLL.dll=None



def registerPath(path):
  """call the mbxmlutils_Eval_registerPath function from the lib of the _getEvalDLL call"""
  import ctypes
  _getEvalDLL().mbxmlutils_Eval_registerPath.argtypes=[ctypes.c_char_p]
  _getEvalDLL().mbxmlutils_Eval_registerPath(path.encode("utf-8"))



def getOriginalFilename():
  """return the (original) filename which contains the currently evaluated element"""
  # call the mbxmlutils_DOMElement_getOriginalFilename function from the lib of the _getEvalDLL call
  import ctypes
  _getEvalDLL().mbxmlutils_DOMElement_getOriginalFilename.restype=ctypes.c_char_p
  return _getEvalDLL().mbxmlutils_DOMElement_getOriginalFilename().decode("utf-8")



def installPrefix():
  """return the base installation directory"""
  return os.path.realpath(os.path.dirname(__file__)+"/../../../..")



def load(filename):
  """load data from a CSV file"""
  return numpy.genfromtxt(filename)
def mbxmlutils_load(filename):
  """load data from a CSV file"""
  return numpy.genfromtxt(filename)



def cardan(*argv):
  """create a transformation matrix from cardan angles"""
  if len(argv)==3:
    alpha=argv[0]
    beta=argv[1]
    gamma=argv[2]
  elif len(argv)==1 and len(argv[0])==3:
    alpha=argv[0][0]
    beta=argv[0][1]
    gamma=argv[0][2]
  else:
    raise RuntimeError('Must be called with a three scalar arguments or one vector argument of length 3.')
  ms=_MathOrSympy(alpha,beta,gamma)

  return _convert(numpy.array([[ms.cos(beta)*ms.cos(gamma),
                              -ms.cos(beta)*ms.sin(gamma),
                              ms.sin(beta)],
                              [ms.cos(alpha)*ms.sin(gamma)+ms.sin(alpha)*ms.sin(beta)*ms.cos(gamma),
                              ms.cos(alpha)*ms.cos(gamma)-ms.sin(alpha)*ms.sin(beta)*ms.sin(gamma),
                              -ms.sin(alpha)*ms.cos(beta)],
                              [ms.sin(alpha)*ms.sin(gamma)-ms.cos(alpha)*ms.sin(beta)*ms.cos(gamma),
                              ms.cos(alpha)*ms.sin(beta)*ms.sin(gamma)+ms.sin(alpha)*ms.cos(gamma),
                              ms.cos(alpha)*ms.cos(beta)]]))



def invCardan(T):
  """create a transformation matrix from inverse cardan angles"""
  ms=_MathOrSympy(T[0][2], T[1][2], T[2][2], T[0][1], T[0][0], T[1][0], T[1][1])
  if T[0][2]<-1-1e-12 or T[0][2]>1+1e-12:
    raise RuntimeError("Argument of invCardan is not a rotation matrix (due to numerical errors)")
  beta=ms.asin(ms.Max(ms.Min(T[0][2], 1.0), -1.0))
  nenner=ms.cos(beta)
  if ms.Abs(nenner)>1e-10:
    alpha=ms.atan2(-T[1][2],T[2][2])
    gamma=ms.atan2(-T[0][1],T[0][0])
  else:
    alpha=0
    gamma=ms.atan2(T[1][0],T[1][1])
  return _convert(numpy.array([alpha, beta, gamma]))



def euler(*argv):
  """create a transformation matrix from euler angles"""
  if len(argv)==3:
    PHI=argv[0]
    theta=argv[1]
    phi=argv[2]
  elif len(argv)==1 and len(argv[0])==3:
    PHI=argv[0][0]
    theta=argv[0][1]
    phi=argv[0][2]
  else:
    raise RuntimeError('Must be called with a three scalar arguments or one vector argument of length 3.')
  ms=_MathOrSympy(PHI,theta,phi)

  return _convert(numpy.array([[ms.cos(phi)*ms.cos(PHI)-ms.sin(phi)*ms.cos(theta)*ms.sin(PHI),
                              -ms.cos(phi)*ms.cos(theta)*ms.sin(PHI)-ms.sin(phi)*ms.cos(PHI),
                              ms.sin(theta)*ms.sin(PHI)],
                              [ms.cos(phi)*ms.sin(PHI)+ms.sin(phi)*ms.cos(theta)*ms.cos(PHI),
                              ms.cos(phi)*ms.cos(theta)*ms.cos(PHI)-ms.sin(phi)*ms.sin(PHI),
                              -ms.sin(theta)*ms.cos(PHI)],
                              [ms.sin(phi)*ms.sin(theta),
                              ms.cos(phi)*ms.sin(theta),
                              ms.cos(theta)]]))



def cardanToAxisAngle(*argv):
  """Convert cardan angle to axis/angle [ax0,ax1,ax2,angle]."""
  import scipy.spatial.transform
  if len(argv)==3:
    angles=[ argv[0], argv[1], argv[2] ]
  elif len(argv)==1 and len(argv[0])==3:
    angles=argv
  else:
    raise RuntimeError('Must be called with a three scalar arguments or one vector argument of length 3.')
  ax = scipy.spatial.transform.Rotation.from_euler('xyz', angles).as_rotvec()
  angle = numpy.linalg.norm(ax)
  if angle<1e-10:
    return [1, 0, 0, angle]
  ax /= angle
  return [ax[0], ax[1], ax[2], angle]



def rotateAboutX(phi):
  """create a transformation matrix from a rotation about x-axis"""
  ms=_MathOrSympy(phi)
  return _convert(numpy.array([[1,0,0],
                              [0,ms.cos(phi),-ms.sin(phi)],
                              [0,ms.sin(phi),ms.cos(phi)]]))



def rotateAboutY(phi):
  """create a transformation matrix from a rotation about y-axis"""
  ms=_MathOrSympy(phi)
  return _convert(numpy.array([[ms.cos(phi),0,ms.sin(phi)],
                              [0,1,0],
                              [-ms.sin(phi),0,ms.cos(phi)]]))



def rotateAboutZ(phi):
  """create a transformation matrix from a rotation about z-axis"""
  ms=_MathOrSympy(phi)
  return _convert(numpy.array([[ms.cos(phi),-ms.sin(phi),0],
                              [ms.sin(phi),ms.cos(phi),0],
                              [0,0,1]]))



def tilde(x):
  """The tilde operator
  If x is a 3-vector return the screw symmetric 3x3-matrix of this vector
  If x a screw symmetric 3x3-matrix return the corresponding 3-vector"""

  if len(x)==3 and not hasattr(x[0], '__len__'):

    return numpy.array([[    0, -x[2],  x[1]], \
                        [ x[2],     0, -x[0]], \
                        [-x[1],  x[0],     0]])

  elif len(x)==3 and len(x[0])==3 and not hasattr(x, 'shape'):

    return numpy.array([x[2][1], x[0][2], x[1][0]])

  elif hasattr(x, 'shape') and x.shape==(3,3):

    return numpy.array([x[2,1], x[0,2], x[1,0]])

  else:
    raise RuntimeError('Must be called with with a 3x3 matrix or a column vector of length 3.')



def _checkInertia(inertia):
  I = numpy.array(inertia)
  if not numpy.allclose(I, I.T, rtol=1e-10, atol=1e-10):
    raise RuntimeError(f"The mass inertia value {I} is not symmetric.")
  # we do not check for none zero diagonal elements since we allow calculation with mass values where a zero mass is allowed



def steinerRule(mass, inertia, com, inertiaOrientation = None):
  """Apply the steiner rule on a inertia.

  If the input "inertia" is a inertia tensor around its center of mass then the
  output is the corresponding inertia tensor around a point "com" away from the center of mass (note that the sign of "com" does not care: com and -com results in the same).
  "mass", which must be positive in this case, is the mass of the object.

  If the input "inertia" is a inertia tensor around a point "com" away from the center of mass then the
  output is the corresponding inertia tensor around the center of mass (note that the sign of "com" does not care: com and -com results in the same).
  "mass", which must be negative, in this case, is the negative mass of the object.

  "inertiaOrientation" is optional, if given, "inertia" is not with respect to the local system L (in which com is given) but with respect to a system K
  and inertiaOrientation defines the transformation matrix between both (T_LK)"""
  _checkInertia(inertia)
  T_LK = numpy.array(inertiaOrientation) if inertiaOrientation is not None else numpy.eye(3)
  inertiaOut = T_LK @ numpy.array(inertia) @ T_LK.T + mass * tilde(numpy.array(com)).T @ tilde(numpy.array(com))
  inertiaOut = (inertiaOut + inertiaOut.T)/2 # make the matrix symmetric again (it may be slightly non-symmetric due to numerics)
  return inertiaOut



def sumMassValues(*massValue):
  """Sum up mass values.
  massValue is a dictionary with the keys
  - "mass":               the mass of body to add
  - "inertia":            the inertia tensor of the body to add; the inertia must be given around its center of mass "com" and with respect to a local coordinate system L
  - "com":                the center of mass of the body to add; the com must be given with respect to a local coordinate system L
  - "inertiaOrientation": optional, if given, "inertia" is not with respect to the local system L but to a system K and inertiaOrientation defines the transformation matrix between both (T_LK)
  Returned is a dictionary with the same keys being the summed up mass values of all arguments where
  - "inertia":            is given around the summed up center of mass and with respect to the local coordinate system L.
  - "com":                is with respect to the local cooridnate system L.
  - "inertiaOrientation": is not provided since "inertia" is always returned with respect to the local coordinate system L (T_LK = eye)."""
  import warnings
  warnings.warn("sumMassValues is deprecated, please use the class MassValues")
  sum_m = 0
  sum_inertia_L = numpy.zeros((3,3))
  sum_mcom = numpy.zeros(3)
  for mv in massValue:
    sum_m += mv["mass"]
    sum_inertia_L += steinerRule(mv["mass"], mv["inertia"], mv["com"], mv.get("inertiaOrientation", numpy.eye(3))) # positive mass -> move from com to none-com
    sum_mcom += mv["mass"] * numpy.array(mv["com"])
  sum_com = sum_mcom / sum_m
  sum_inertia_C = steinerRule(-sum_m, sum_inertia_L, sum_com) # negative mass -> move from none-com to com
  sum_inertia_C = (sum_inertia_C + sum_inertia_C.T)/2 # make the matrix symmetric again (it may be slightly non-symmetric due to numerics)
  return { "mass": sum_m, "inertia": sum_inertia_C, "com": sum_com}



class MassValues():
  """Mass related values of a rigid-body: mass, center of gravity and inertia tensor.
  The following members exist:
  - mass:               the mass of rigid-body
  - com:                the center of mass of the rigid-body; the com must be given with respect to a local coordinate system L
  - inertia:            the inertia tensor of the rigid-body; the inertia must be given around its center of mass "com" and with respect to a local coordinate system L"""
  def __init__(self, mass=0, com=numpy.zeros((3,)), inertia=numpy.zeros((3,3))):
    """Create an MassValues instance with mass, com and inertia"""
    self.mass=mass
    self.com=numpy.array(com)
    self.inertia=numpy.array(inertia)
    _checkInertia(self.inertia)
  def __repr__(self):
    """Print the mass values"""
    inertiaStr = numpy.array2string(self.inertia).replace("\n", "")
    return f'MassValues(mass={self.mass}, com={self.com}, inertia={inertiaStr})'
  def toDict(self):
    """Represent the mass values as a dict.
    This dict can be used to construct the class again using MassValues(**dict)"""
    return {"mass": self.mass, "com": self.com.tolist(), "inertia": self.inertia.tolist()}
  def copy(self):
    """Deep copy the mass values instance"""
    return MassValues(mass=self.mass, com=self.com, inertia=self.inertia)
  def __add__(self, rhs):
    """Add two mass values: both, the lhs and rhs must be represented in the same local coordinate system L"""
    sum_m = self.mass +\
            rhs.mass
    sum_inertia_L = steinerRule(self.mass, self.inertia, self.com) +\
                    steinerRule(rhs.mass , rhs.inertia , rhs.com   ) # positive mass -> move from com to none-com
    sum_mcom = self.mass * self.com +\
               rhs.mass  * rhs.com
    sum_com = sum_mcom / sum_m
    sum_inertia_C = steinerRule(-sum_m, sum_inertia_L, sum_com) # negative mass -> move from none-com to com
    sum_inertia_C = (sum_inertia_C + sum_inertia_C.T)/2 # make the matrix symmetric again (it may be slightly non-symmetric due to numerics)
    return MassValues(mass=sum_m, com=sum_com, inertia=sum_inertia_C)
  def __sub__(self, rhs):
    """Substract a mass value from another: both, the lhs and rhs must be represented in the same local coordinate system L"""
    # mv1 - mv2 = mv1 + mv2n with mv2n being mv2 with a negative sign for mass and inertia
    rhsNeg = rhs.copy()
    rhsNeg.mass *= -1
    rhsNeg.inertia *= -1
    return self+rhsNeg
  def __mul__(self, fac):
    """Multiply a mass value with a scalar: multiplies mass and inertia with the factor"""
    res = self.copy()
    res.mass *= fac
    res.inertia *= fac
    return res
  def __rmul__(self, fac):
    """Multiply a mass value with a scalar: multiplies mass and inertia with the factor"""
    # call the commutative multiply operator
    return self * fac
  def __truediv__(self, fac):
    """Divide a mass value with a scalar: divides mass and inertia by the factor"""
    # call the multiply operator with the inverse factor
    return self * (1/fac)



def inertiaCuboid(mass, lx, ly, lz):
  """Returns the inertia around the center of mass of a homogeneous, solid cuboid with the dimensions lx, ly, lz."""
  return numpy.array([
    [1/12*mass*(ly**2+lz**2),0,0],
    [0,1/12*mass*(lx**2+lz**2),0],
    [0,0,1/12*mass*(lx**2+ly**2)],
  ])
def inertiaCylinder(mass, r, h):
  """Returns the inertia around the center of mass of a homogeneous, solid cylinder with radius r and height h.
  The cylinder rotation axis is the x-axis (h is along x-axis)."""
  return numpy.array([
    [1/2*mass*r**2,0,0],
    [0,1/12*mass*(3*r**2+h**2),0],
    [0,0,1/12*mass*(3*r**2+h**2)],
  ])



def rgbColor(*argv):
  """return the HSV color of the given RGB values (0-1)"""
  import colorsys
  if len(argv)==3:
    red=argv[0]
    green=argv[1]
    blue=argv[2]
  elif len(argv)==1 and len(argv[0])==3:
    red=argv[0][0]
    green=argv[0][1]
    blue=argv[0][2]
  else:
    raise RuntimeError('Must be called with a three scalar arguments or one vector argument of length 3.')
  return numpy.array(colorsys.rgb_to_hsv(red, green, blue))



def namedColor(name):
  """return the HSV color of the given CSS color name which can also be a HEX color (#XXXXXX)
  see https://www.w3.org/wiki/CSS/Properties/color/keywords"""
  if namedColor.nameToHEX is None:
    namedColor.nameToHEX={
      "black": "#000000",
      "silver": "#c0c0c0",
      "gray": "#808080",
      "white": "#ffffff",
      "maroon": "#800000",
      "red": "#ff0000",
      "purple": "#800080",
      "fuchsia": "#ff00ff",
      "green": "#008000",
      "lime": "#00ff00",
      "olive": "#808000",
      "yellow": "#ffff00",
      "navy": "#000080",
      "blue": "#0000ff",
      "teal": "#008080",
      "aqua": "#00ffff",

      "aliceblue": "#f0f8ff",
      "antiquewhite": "#faebd7",
      "aqua": "#00ffff",
      "aquamarine": "#7fffd4",
      "azure": "#f0ffff",
      "beige": "#f5f5dc",
      "bisque": "#ffe4c4",
      "black": "#000000",
      "blanchedalmond": "#ffebcd",
      "blue": "#0000ff",
      "blueviolet": "#8a2be2",
      "brown": "#a52a2a",
      "burlywood": "#deb887",
      "cadetblue": "#5f9ea0",
      "chartreuse": "#7fff00",
      "chocolate": "#d2691e",
      "coral": "#ff7f50",
      "cornflowerblue": "#6495ed",
      "cornsilk": "#fff8dc",
      "crimson": "#dc143c",
      "cyan": "#00ffff",
      "darkblue": "#00008b",
      "darkcyan": "#008b8b",
      "darkgoldenrod": "#b8860b",
      "darkgray": "#a9a9a9",
      "darkgreen": "#006400",
      "darkgrey": "#a9a9a9",
      "darkkhaki": "#bdb76b",
      "darkmagenta": "#8b008b",
      "darkolivegreen": "#556b2f",
      "darkorange": "#ff8c00",
      "darkorchid": "#9932cc",
      "darkred": "#8b0000",
      "darksalmon": "#e9967a",
      "darkseagreen": "#8fbc8f",
      "darkslateblue": "#483d8b",
      "darkslategray": "#2f4f4f",
      "darkslategrey": "#2f4f4f",
      "darkturquoise": "#00ced1",
      "darkviolet": "#9400d3",
      "deeppink": "#ff1493",
      "deepskyblue": "#00bfff",
      "dimgray": "#696969",
      "dimgrey": "#696969",
      "dodgerblue": "#1e90ff",
      "firebrick": "#b22222",
      "floralwhite": "#fffaf0",
      "forestgreen": "#228b22",
      "fuchsia": "#ff00ff",
      "gainsboro": "#dcdcdc",
      "ghostwhite": "#f8f8ff",
      "gold": "#ffd700",
      "goldenrod": "#daa520",
      "gray": "#808080",
      "green": "#008000",
      "greenyellow": "#adff2f",
      "grey": "#808080",
      "honeydew": "#f0fff0",
      "hotpink": "#ff69b4",
      "indianred": "#cd5c5c",
      "indigo": "#4b0082",
      "ivory": "#fffff0",
      "khaki": "#f0e68c",
      "lavender": "#e6e6fa",
      "lavenderblush": "#fff0f5",
      "lawngreen": "#7cfc00",
      "lemonchiffon": "#fffacd",
      "lightblue": "#add8e6",
      "lightcoral": "#f08080",
      "lightcyan": "#e0ffff",
      "lightgoldenrodyellow": "#fafad2",
      "lightgray": "#d3d3d3",
      "lightgreen": "#90ee90",
      "lightgrey": "#d3d3d3",
      "lightpink": "#ffb6c1",
      "lightsalmon": "#ffa07a",
      "lightseagreen": "#20b2aa",
      "lightskyblue": "#87cefa",
      "lightslategray": "#778899",
      "lightslategrey": "#778899",
      "lightsteelblue": "#b0c4de",
      "lightyellow": "#ffffe0",
      "lime": "#00ff00",
      "limegreen": "#32cd32",
      "linen": "#faf0e6",
      "magenta": "#ff00ff",
      "maroon": "#800000",
      "mediumaquamarine": "#66cdaa",
      "mediumblue": "#0000cd",
      "mediumorchid": "#ba55d3",
      "mediumpurple": "#9370db",
      "mediumseagreen": "#3cb371",
      "mediumslateblue": "#7b68ee",
      "mediumspringgreen": "#00fa9a",
      "mediumturquoise": "#48d1cc",
      "mediumvioletred": "#c71585",
      "midnightblue": "#191970",
      "mintcream": "#f5fffa",
      "mistyrose": "#ffe4e1",
      "moccasin": "#ffe4b5",
      "navajowhite": "#ffdead",
      "navy": "#000080",
      "oldlace": "#fdf5e6",
      "olive": "#808000",
      "olivedrab": "#6b8e23",
      "orange": "#ffa500",
      "orangered": "#ff4500",
      "orchid": "#da70d6",
      "palegoldenrod": "#eee8aa",
      "palegreen": "#98fb98",
      "paleturquoise": "#afeeee",
      "palevioletred": "#db7093",
      "papayawhip": "#ffefd5",
      "peachpuff": "#ffdab9",
      "peru": "#cd853f",
      "pink": "#ffc0cb",
      "plum": "#dda0dd",
      "powderblue": "#b0e0e6",
      "purple": "#800080",
      "red": "#ff0000",
      "rosybrown": "#bc8f8f",
      "royalblue": "#4169e1",
      "saddlebrown": "#8b4513",
      "salmon": "#fa8072",
      "sandybrown": "#f4a460",
      "seagreen": "#2e8b57",
      "seashell": "#fff5ee",
      "sienna": "#a0522d",
      "silver": "#c0c0c0",
      "skyblue": "#87ceeb",
      "slateblue": "#6a5acd",
      "slategray": "#708090",
      "slategrey": "#708090",
      "snow": "#fffafa",
      "springgreen": "#00ff7f",
      "steelblue": "#4682b4",
      "tan": "#d2b48c",
      "teal": "#008080",
      "thistle": "#d8bfd8",
      "tomato": "#ff6347",
      "turquoise": "#40e0d0",
      "violet": "#ee82ee",
      "wheat": "#f5deb3",
      "white": "#ffffff",
      "whitesmoke": "#f5f5f5",
      "yellow": "#ffff00",
      "yellowgreen": "#9acd32",
    }
  hexColor = namedColor.nameToHEX.get(name.lower(), name)
  if hexColor[0]!="#" or len(hexColor)!=7:
    raise RuntimeError(f"Invalid color name: {name}")
  return rgbColor(int(hexColor[1:3], 16)/255, int(hexColor[3:5], 16)/255, int(hexColor[5:7], 16)/255)
namedColor.nameToHEX=None



def embedIvImage(filename):
  """Create a IV 'image' token, usable e.g. in Texture2, which equals the image in filename."""
  import PIL.Image
  im = PIL.Image.open(filename)
  l = len(im.getpixel((0,0)))
  if l<3:
    raise RuntimeError("Only RGB and RGBA images can be handled by embedIvImage for now")
  out=[]
  for y in reversed(range(0,im.size[1])):
    for x in range(0,im.size[0]):
      p = im.getpixel((x,y))
      if l==4:
        n = p[0]*256**3+p[1]*256**2+p[2]*256+p[3]
      else:
        n = p[0]*256**2+p[1]*256+p[2]
      out.append(hex(n))
  return f"image {im.size[0]} {im.size[1]} {l} "+" ".join(out)



def testDummyIvSphere(R, color1=namedColor("#505050"), color2=namedColor("yellow"), trans=0, N=5):
  """Create a IV content to visualize a test dummy sphere:
  a sphere devided into 8 sections each with color1 or color2"""
  import colorsys
  import math
  normal = []
  for a in numpy.linspace(0,90*math.pi/180,N):
    for b in numpy.linspace(0,90*math.pi/180,N):
      r = math.cos(b)
      normal.extend([r*math.sin(a),r*math.cos(a),math.sin(b)])
  normal=numpy.array(normal)
  point = R*normal
  coordOrNormalIndex = []
  for a in range(0,N-1):
    for b in range(0,N-1):
      coordOrNormalIndex.extend([a*N+b,a*N+b+1,(a+1)*N+b+1,(a+1)*N+b,-1])
  def eighthSphere(color, a,b,g):
    return f'''
Transform {{
  rotation {" ".join(map(lambda x: str(x), cardanToAxisAngle(a,b,g)))}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor {" ".join(map(lambda x: str(x), colorsys.hsv_to_rgb(*color)))}
          transparency {trans}
        }}
      }}
      geometry USE mbxmlutils_comIVSphere
    }}
  ]
}}
'''
  ret = f'''#VRML V2.0 utf8
Shape {{
  appearance Appearance {{
    material Material {{
      diffuseColor {" ".join(map(lambda x: str(x), colorsys.hsv_to_rgb(*color1)))}
    }}
  }}
  geometry DEF mbxmlutils_comIVSphere IndexedFaceSet {{
    coord Coordinate {{
      point [
        {" ".join(map(lambda x: str(x), point))}
      ]
    }}
    normal Normal {{
      vector [
        {" ".join(map(lambda x: str(x), normal))}
      ]
    }}
    coordIndex [
      {" ".join(map(lambda x: str(x), coordOrNormalIndex))}
    ]
    normalIndex [
      {" ".join(map(lambda x: str(x), coordOrNormalIndex))}
    ]
    solid TRUE
  }}
}}
{eighthSphere(color2,       0,0, 90*math.pi/180)}
{eighthSphere(color1,       0,0,180*math.pi/180)}
{eighthSphere(color2,       0,0,270*math.pi/180)}
{eighthSphere(color1, math.pi,0,  0*math.pi/180)}
{eighthSphere(color2, math.pi,0, 90*math.pi/180)}
{eighthSphere(color1, math.pi,0,180*math.pi/180)}
{eighthSphere(color2, math.pi,0,270*math.pi/180)}
'''
  return ret



# a simply dictionary on module level to store data.
# the lifetime of data is the lifetime of the python evaluator.
# This can be used to store any data and access it later on (but take care about memory usage when large data is stored)
staticData=dict()
