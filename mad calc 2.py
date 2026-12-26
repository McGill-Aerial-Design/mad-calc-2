import xfoil
from matplotlib import pyplot as plt
import math
import numpy as np
from pathlib import Path
import subprocess
import sys
import multiprocessing


# axis dirextions:
# positive x: towards tail
# positive y: starboard
# positive z: up

# moments are [pitch, roll, yaw]
# positive pitch: up
# positive roll: right
# positive yaw: right


KINEMATIC_VISCOSITY = 1.42e-5 # sea level at 10 degrees C
AIR_DENSITY = 1.225
AIR_TEMPERATURE = 273.15 + 10
N_CRIT = 7 # lower numbers -> more turbulent conditions

CL_MULTIPLIER = 1 / 1.5
CD_MULTIPLIER = 10
CM_MULTIPLIER = 1 / 1.5

XFOIL_FAIL_TOLERANCE = 2
REYNOLDS_MAX_INTERPOLATION_RATIO = 1.2
MACH_INTERPOLATION_DISTANCE = 0.1
MAX_THREADS = 4

ARROW_SIZE_MULTIPLIER = 0.1



# pfd display:

_PFD_SCRIPT = """
import sys
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import QTimer
from pyG5.pyG5View import pyG5AIWidget, g5Width, g5Height

app = QApplication(sys.argv)
window = QMainWindow()
pfd = pyG5AIWidget(window)
window.setCentralWidget(pfd)
window.resize(g5Width, g5Height)
window.setWindowTitle("MAD-Calc 2 PFD")
window.show()

# Read lines from stdin without blocking Qt
import select
def poll_stdin():
    latest = None
    while select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            app.quit()
            return
        latest = line
    if latest:
        data = latest.split(",")
        pfd.pitchAngle(float(data[0]))
        pfd.rollAngle(float(data[1]))
        pfd.ktas(float(data[2]))      # not traditional definition. shows magnitude of airspeed, even if not in direction of aircraft
        pfd.kias(float(data[3]))      # component of airspeed parallel to the pitot tube
        pfd.altitude(float(data[4]))
        pfd.slip(float(data[5]))
        pfd.gs(float(data[6]) / 33.86389)          # using this to display heading, because no hdg indicator, and we don't care about ground speed
        pfd.alt_setting(10 * float(data[7]) / 33.86389) # using this to display angle of attack, since we don't need altimeter setting

        # maybe add more display parameters here later

timer = QTimer()
timer.timeout.connect(poll_stdin)
timer.start(20)
sys.exit(app.exec())
"""

if __name__ == "__main__":
    pfd_proc = subprocess.Popen(
        [sys.executable, "-c", _PFD_SCRIPT],
        stdin=subprocess.PIPE,
        text=True
    )

def update_pfd(pitch, roll, airspeed, AoA, altitude, sideslip, heading):
    if pfd_proc.poll() is None:
        indicatedAirspeed = airspeed * math.cos(math.radians(AoA))
        msg = str(pitch) + "," + str(roll) + "," + str(airspeed) + "," + str(indicatedAirspeed) + "," + str(altitude) + "," + str(-sideslip) + "," + str(heading) + "," + str(AoA) + "\n"
        pfd_proc.stdin.write(msg)
        pfd_proc.stdin.flush()







def get_reynolds(chord, v):
    return int(chord * v / (KINEMATIC_VISCOSITY))

def get_mach(airspeed):
    return airspeed / math.sqrt(1.4 * 287 * AIR_TEMPERATURE)

def airfoil_full_name(baseName, flapx, flapy, flapang):
    """
    flapx = position of hinge along chord (0-1)
    flapy = height of hinge between bottom and top surface of wing (0-1)
    """
    if flapang == 0:
        return baseName
    return baseName + "_f" + str(int(100 * flapx)) + "_" + str(int(100 * flapy)) + "_" + str(int(flapang))

def get_airfoil_cache_file_path(fullname, reynolds, mach):
    if mach == 0:
        return "xfoilcache/" + fullname + "_Re=" + str(int(reynolds)) + "_nCrit=" + str(int(N_CRIT)) + ".csv"
    return "xfoilcache/" + fullname + "_Re=" + str(int(reynolds)) + "_nCrit=" + str(int(N_CRIT)) + "_M="+ str(int(100 * mach)) + ".csv"

def xFoil_generate_csv_naca(nacaCode, reynolds, mach, d=0.1):
    xf = xfoil.XFoil()
    xf.naca(nacaCode)
    return xFoil_generate_csv(xf, "NACA" + str(nacaCode), reynolds, mach, d=d)

def get_selig_data(name):
    x = []
    y = []
    file = open("airfoils/" + name + ".dat", "r")
    for line in file.read().split("\n")[1:]:
        if line != "":
            line = line.split()
            x.append(float(line[0]))
            y.append(float(line[1]))
    file.close()
    return [x, y]
    
def xFoil_generate_csv_selig(name, reynolds, mach, d=0.1):
    x, y = get_selig_data(name)
    xf = xfoil.XFoil()
    xf.airfoil = xfoil.Airfoil(np.array(x), np.array(y))
    return xFoil_generate_csv(xf, name, reynolds, mach, d=d)

def xFoil_generate_csv(xf, name, reynolds, mach, d=0.1):
    reynolds = int(reynolds)
    print(" [ running xFoil on '", name, "' with Re =", reynolds, "at mach", round(mach, 3), end=" ] ... ")
    xf.repanel(n_nodes=300)
    xf.Re = reynolds
    xf.max_iter = 500
    xf.mach = mach
    xf.n_crit = N_CRIT

    results = []

    xf.reset_bls()  
    AoA = 0 - d
    numFails = 0
    while numFails < XFOIL_FAIL_TOLERANCE or AoA > -5:
        cl, cd, cm, cp = xf.a(AoA)
        failed = False
        if math.isnan(cl) or math.isnan(cd) or math.isnan(cm):
            numFails += 1
        else:
            numFails = 0
            results.append([AoA, cl, cd, cm])
        AoA -= d

    results = results[::-1]


    xf.reset_bls() 
    AoA = 0
    numFails = 0
    while numFails < XFOIL_FAIL_TOLERANCE or AoA < 5:
        cl, cd, cm, cp = xf.a(AoA)
        
        if math.isnan(cl) or math.isnan(cd) or math.isnan(cm):
            numFails += 1
        else:
            numFails = 0
            results.append([AoA, cl, cd, cm])
        AoA += d
    
    file = open(get_airfoil_cache_file_path(name, reynolds, mach), "w")
    for line in results:
        AoA, cl, cd, cm = line
        AoA = str(AoA)
        cl = str(cl)
        cd = str(cd)
        cm = str(cm)
        file.write(",".join([AoA, cl, cd, cm]) + "\n")
    file.close()

    print("done")
    return results


def get_available_flapangles(name, flapx, flapy): # returns list of angles for which selig .dat coordinate file was provided
    angles = []
    for i in range(-90, 90):
        try:
            file = open("airfoils/" + airfoil_full_name(name, flapx, flapy, i) + ".dat", "r")
            file.close()
            angles.append(i)
        except:
            pass
    return angles


def choose_interpol_flap_angles(flapang, availableAngles):
    if len(availableAngles) == 0:
        print("ERROR: No coordinate file available")
        return [None, None]

    if flapang in availableAngles:
        return [flapang, flapang]

    if flapang < availableAngles[0]:
        print("Warning: ", flapang, "outside of flap data range for airfoil")
        return [availableAngles[0], availableAngles[0]]

    if flapang > availableAngles[-1]:
        print("Warning: ", flapang, "outside of flap data range for airfoil")
        return [availableAngles[-1], availableAngles[-1]]

    for i in range(0, len(availableAngles)):
        if flapang < availableAngles[i]:
            return [availableAngles[i-1], availableAngles[i]]


def get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach):
    name = airfoil_full_name(name, flapx, flapy, flapang)

    try:
        data = []
        file = open(get_airfoil_cache_file_path(name, reynolds, mach), "r")
        for line in file.read().split("\n"):
            if line != "":
                line = line.split(",")
                for i in range(0, 4):
                    line[i] = float(line[i])
                data.append(line)
        file.close()
        return data
    
    except:
        return xFoil_generate_csv_selig(name, reynolds, mach)

def bulk_run_xfoil(name, flapx, flapy, flapangs, reynoldsList, machs):
    tasks = []
    for flapang in flapangs:
        for reynolds in reynoldsList:
            if reynolds != 0:
                for mach in machs:
                    tasks.append([name, flapx, flapy, flapang, reynolds, mach])

    with multiprocessing.Pool(processes=MAX_THREADS) as pool:
        pool.starmap(get_xfoil_data_no_interpolation, tasks)


def interpolate_xfoil(data1, data2, ratio):
    if data1 == None or data2 == None:
        return None
    
    xfoilData = []
    i = 0
    j = 0
    maxCD1 = 0
    maxCD2 = 0
    while i < len(data1) or j < len(data2):
        point1 = None
        point2 = None
        
        if i < len(data1) and j < len(data2):
            point1 = data1[i]
            point2 = data2[j]
            
            if point1[2] > maxCD1:
                maxCD1 =point1[2]
            if point2[2] > maxCD2:
                maxCD2 =point2[2]
                
            if point1[0] == point2[0]:
                newPoint = [point1[0]]
                for k in range(1, 4):
                    newPoint.append(point1[k] + ratio * (point2[k] - point1[k]))
                xfoilData.append(newPoint)
                i += 1
                j += 1

            elif point1[0] > point2[0]:
                j += 1
            else:
                i += 1

        elif i < len(data1):
            point1 = data1[i]
            point2 = [point1[0], 0, maxCD2, 0]
            newPoint = [point1[0]]
            for k in range(1, 4):
                newPoint.append(point1[k] + ratio * (point2[k] - point1[k]))
            xfoilData.append(newPoint)
            i += 1
            
        else:
            point2 = data2[j]
            point1 = [point2[0], 0, maxCD1, 0]
            newPoint = [point1[0]]
            for k in range(1, 4):
                newPoint.append(point1[k] + ratio * (point2[k] - point1[k]))
            xfoilData.append(newPoint)
            j += 1

            
        
    return xfoilData

def get_xfoil_data_no_reynolds_interpolation(name, flapx, flapy, flapang, reynolds, mach, availableAngles=None): # allow interpolation between flap angles
    if availableAngles == None:
        availableAngles = get_available_flapangles(name, flapx, flapy)
    
    a1, a2 = choose_interpol_flap_angles(flapang, availableAngles)
    if a1 == a2:
        return get_xfoil_data_no_interpolation(name, flapx, flapy, a1, reynolds, mach)

    data1 = get_xfoil_data_no_interpolation(name, flapx, flapy, a1, reynolds, mach)
    data2 = get_xfoil_data_no_interpolation(name, flapx, flapy, a2, reynolds, mach)
    ratio = (flapang - a1) / (a2 - a1)
    return interpolate_xfoil(data1, data2, ratio)
    


def get_already_calculated_reynolds(name, flapx, flapy, flapang, mach):
    folder = Path("./xfoilcache")
    end = "_M=" + str(int(100 * mach)) + ".csv"
    if mach == 0:
        end = ".csv"
    files = [str(f) for f in folder.iterdir() if f.is_file()]
    available = []
    for f in files:
        if f.endswith("_nCrit=" + str(N_CRIT) + end) and f.startswith("xfoilcache/" + airfoil_full_name(name, flapx, flapy, flapang) + "_Re="):
            r = f[f.find("Re=") + 3 : f.find("_nCrit=")]
            available.append(int(r))
    return sorted(available)


def get_xfoil_data_no_flap_interpolation(name, flapx, flapy, flapang, reynolds, mach):  # interpolates between reynolds numbers if within tolerance
    if reynolds == 0:
        return None
    available = get_already_calculated_reynolds(name, flapx, flapy, flapang, mach)
    if available == []:
        return get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach)
    
    if reynolds < available[0]:
        if available[0] / reynolds > REYNOLDS_MAX_INTERPOLATION_RATIO:
            return get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach)
        get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, available[0] / REYNOLDS_MAX_INTERPOLATION_RATIO, mach)
        available = get_already_calculated_reynolds(name, flapx, flapy, flapang, mach)
    
    if reynolds > available[-1]:
        if reynolds / available[-1] > REYNOLDS_MAX_INTERPOLATION_RATIO:
            return get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach)
        get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, available[-1] * REYNOLDS_MAX_INTERPOLATION_RATIO, mach)
        available = get_already_calculated_reynolds(name, flapx, flapy, flapang, mach)


    
    for i in range(0, len(available)):
        if reynolds == available[i]:
            return get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach)
        
        if reynolds < available[i]:
            r1 = available[i-1]
            r2 = available[i]

            if (r2 / r1) > REYNOLDS_MAX_INTERPOLATION_RATIO * 1.01:
                
                if r2 / reynolds < REYNOLDS_MAX_INTERPOLATION_RATIO:
                    get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, r2 / REYNOLDS_MAX_INTERPOLATION_RATIO, mach)
                    #print(reynolds, r1, r2, r2/reynolds, r2 / REYNOLDS_MAX_INTERPOLATION_RATIO, r2 / r1)
                    return get_xfoil_data_no_flap_interpolation(name, flapx, flapy, flapang, reynolds, mach)

                if reynolds / r1 < REYNOLDS_MAX_INTERPOLATION_RATIO:
                    get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, r1 * REYNOLDS_MAX_INTERPOLATION_RATIO, mach)
                    return get_xfoil_data_no_flap_interpolation(name, flapx, flapy, flapang, reynolds, mach)
                
                return get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, reynolds, mach)
                
            ratio = (reynolds - r1) / (r2 - r1)
            data1 = get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, r1, mach)
            data2 = get_xfoil_data_no_interpolation(name, flapx, flapy, flapang, r2, mach)
            return interpolate_xfoil(data1, data2, ratio)


def get_xfoil_data_no_mach_interpolation(name, flapx, flapy, flapang, reynolds, mach, availableAngles=None):
    if availableAngles == None:
        availableAngles = get_available_flapangles(name, flapx, flapy)

    a1, a2 = choose_interpol_flap_angles(flapang, availableAngles)
    
    if a1 == a2:
        return get_xfoil_data_no_flap_interpolation(name, flapx, flapy, flapang, reynolds, mach)

    data1 = get_xfoil_data_no_flap_interpolation(name, flapx, flapy, a1, reynolds, mach)
    data2 = get_xfoil_data_no_flap_interpolation(name, flapx, flapy, a2, reynolds, mach)
    ratio = (flapang - a1) / (a2 - a1)
    
    return interpolate_xfoil(data1, data2, ratio)


def get_xfoil_data(name, flapx, flapy, flapang, reynolds, mach, availableAngles=None):
    #if mach < 0.3:
    #    mach = 0 # get same results anyway, so spend less time generating xfoil data
    
    mach1 = mach - mach % MACH_INTERPOLATION_DISTANCE
    mach2 = mach1 + MACH_INTERPOLATION_DISTANCE

    if mach == mach1:
        return get_xfoil_data_no_mach_interpolation(name, flapx, flapy, flapang, reynolds, mach, availableAngles)

    data1 = get_xfoil_data_no_mach_interpolation(name, flapx, flapy, flapang, reynolds, mach1, availableAngles)
    data2 = get_xfoil_data_no_mach_interpolation(name, flapx, flapy, flapang, reynolds, mach2, availableAngles)
    ratio = (mach - mach1) / (mach2 - mach1)

    return interpolate_xfoil(data1, data2, ratio)


def get_angular_acceleration(moment, Ixx, Iyy, Izz, Ixy, Ixz, Iyz, pitchRate, rollRate, yawRate):
    wx = -math.radians(rollRate)
    wy = math.radians(pitchRate)
    wz = -math.radians(yawRate)
    Lx =  Ixx * wx - Ixy * wy - Ixz * wz
    Ly = -Ixy * wx + Iyy * wy - Iyz * wz
    Lz = -Ixz * wx - Iyz * wy + Izz * wz
    tauX = -moment[1] + Ly * wz - Lz * wy
    tauY =  moment[0] + Lz * wx - Lx * wz
    tauZ = -moment[2] + Lx * wy - Ly * wx
    det = Ixx * (Iyy*Izz - Iyz**2) - Ixy * (Ixy*Izz + Ixz*Iyz) - Ixz * (Ixy*Iyz + Ixz * Iyy)

    #inverse matrix:
    a = (Iyy*Izz - Iyz**2) / det
    b = (Ixy*Izz + Ixz*Iyz) / det
    c = (Ixy*Iyz + Iyy*Ixz) / det
    e = (Ixx*Izz - Ixz**2) / det
    f = (Ixx*Iyz + Ixy*Ixz) / det
    i = (Ixx*Iyy - Ixy**2) / det
    
    x = a*tauX + b*tauY + c*tauZ
    y = b*tauX + e*tauY + f*tauZ
    z = c*tauX + f*tauY + i*tauZ

    return [math.degrees(y), -math.degrees(x), -math.degrees(z)]

def moment_from_force(f, cg, origin):
    arm = add_vectors(origin, scale_vector(cg, -1))
    moment = [0, 0, 0]

    moment[0] = -f[2] * arm[0] + f[0] * arm[2]
    moment[1] = -f[2] * arm[1] + f[1] * arm[2]
    moment[2] =  f[0] * arm[1] - f[1] * arm[0]

    return moment

def rotate_point(x, y, angle_degrees):
    theta = math.radians(angle_degrees)
    c = math.cos(theta)
    s = math.sin(theta)
    
    x_new = x * c - y * s
    y_new = x * s + y * c
    return [x_new, y_new]

def scale_vector(vec, scale):
    return [i * scale for i in vec]

def add_vectors(vec1, vec2):
    res = []
    for i in range(0, len(vec1)):
        res.append(vec1[i] + vec2[i])
    return res

def str_to_bool(s):
    if s.upper() in ["TRUE", "YES", "1"]:
        return True
    return False

def evaluate(string, variables=None):
    if variables == None:
        variables = []

    piDefined = False
    for var in variables:
        if var[0] == "pi":
            piDefined = True
    
    if not piDefined:
        variables.append(["pi", str(math.pi)])
    
    changed = True
    count = 0
    while changed:
        changed = False
        for var in variables:
            count += 1
            if var[0] in string:
                string = string.replace(var[0], var[1])
                changed = True
            if count > 50:
                print("ERROR: recustive variables")
                return 0
    
    if " " in string:
        string = string.replace(" ", "")

    if "**" in string:
        string = string.replace("**", "^")

    checkList = ["--", "+-", "-+", "++"]
    done = False
    while not done:
        done = True
        if "--" in string:
            string = string.replace("--", "+")
            done = False
        if "+-" in string:
            string = string.replace("+-", "-")
            done = False
        if "-+" in string:
            string = string.replace("-+", "-")
            done = False
        if "++" in string:
            string = string.replace("++", "+")
            done = False

    if string == "":
        return 0
    
    try: return float(string)
    except: pass

    if "(" in string:
        start = string[0:string.find("(")]
        sub = ""
        depth = 1
        string = string[string.find("(")+1 :]
        while depth != 0 and string != "":
            if string[0] == "(":
                depth += 1
            elif string[0] == ")":
                depth -= 1

            if depth != 0:
                sub += string[0]
            string = string[1:]

        return evaluate(start + str(evaluate(sub)) + string)

    if "+" in string or "-" in string:
        loc = -1
        addsub = 1 # 1 for addition, -1 for subtraction
        if "+" in string:
            if string.rfind("+") > loc:
                loc = string.rfind("+")
        if "-" in string:
            if string.rfind("-") > loc:
                addsub = -1
                loc = string.rfind("-")

        if string[loc-1] not in "*/":
            return evaluate(string[0:loc]) + addsub * evaluate(string[loc+1:])

    if "*" in string or "/" in string or "%" in string:
        loc = -1
        operator = ""
        if "*" in string:
            if string.rfind("*") > loc:
                loc = string.rfind("*")
                operator = "*"
        if "/" in string:
            if string.rfind("/") > loc:
                operator = "/"
                loc = string.rfind("/")
        if "%" in string:
            if string.rfind("%") > loc:
                operator = "%"
                loc = string.rfind("%")
        
        if operator == "/":
            return evaluate(string[0:loc]) / evaluate(string[loc+1:])
        elif operator == "*":
            return evaluate(string[0:loc]) * evaluate(string[loc+1:])
        return evaluate(string[0:loc]) % evaluate(string[loc+1:])

    if "sin" in string or "cos" in string or "tan" in string or "log" in string or "ln" in string or "rad" in string or "deg" in string:
        loc = -1
        operator = ""
        for op in ["sin", "cos", "tan", "log", "ln", "rad", "deg"]:
            if op in string:
                if string.rfind(op) > loc:
                    loc = string.rfind(op)
                    operator = op

        if operator == "sin":
            return evaluate(string[0:loc] + str(math.sin(evaluate(string[loc+3:]))))
        if operator == "cos":
            return evaluate(string[0:loc] + str(math.cos(evaluate(string[loc+3:]))))
        if operator == "tan":
            return evaluate(string[0:loc] + str(math.tan(evaluate(string[loc+3:]))))
        if operator == "log":
            return evaluate(string[0:loc] + str(math.log10(evaluate(string[loc+3:]))))
        if operator == "ln":
            return evaluate(string[0:loc] + str(math.log(evaluate(string[loc+2:]))))
        if operator == "rad":
            return evaluate(string[0:loc] + str(math.radians(evaluate(string[loc+3:]))))
        if operator == "deg":
            return evaluate(string[0:loc] + str(math.degrees(evaluate(string[loc+3:]))))

    if "^" in string:
        loc = string.find("^")
        return evaluate(string[0:loc]) ** evaluate(string[loc+1:])

    return 0


class AeroElement:
    def __init__(self, name, chord, incidence, width, flapx, flapy, flapang, x, y, z):
        self.incidence = incidence
        self.name = name
        self.chord = chord
        self.S = chord * width
        self.flapx = flapx
        self.flapy = flapy
        self.flapang = flapang
        self.position = [x, y, z]
        self.availableFlapAngles = get_available_flapangles(name, flapx, flapy)
        self.interpolFlapAngles = choose_interpol_flap_angles(flapang, self.availableFlapAngles)
        self.xfoilData = None
        self.lift = 0
        self.drag = 0
        self.moment = 0
        self.inverted = False
        self.stalled = True
        self.lastCalcModelIncidence = 0 # incidence of model when forces were last updated

    def nearest_flap_angle(self):
        if self.interpolFlapAngles == [None, None]:
            print("ERROR: no flap angle for airfoil '", self.name + "'")
        if abs(self.interpolFlapAngles[1] - self.flapang) < abs(self.interpolFlapAngles[0] - self.flapang):
            return self.interpolFlapAngles[1]
        return self.interpolFlapAngles[0]

    def display_outline(self, parentModel):
        fullName = airfoil_full_name(self.name, self.flapx, self.flapy, self.nearest_flap_angle())
        x, y, z = self.position
        if self.stalled:
            parentModel.diagram_draw_airfoil(fullName, x, y, z, self.chord, self.incidence, "orange", self.inverted)
        else:
            parentModel.diagram_draw_airfoil(fullName, x, y, z, self.chord, self.incidence, "blue", self.inverted)

    def display_forces(self, parentModel):
        x, y, z = self.position
        x += self.chord / 4
        lift, drag = self.get_force_vectors()
        lx, ly, lz = scale_vector(lift, ARROW_SIZE_MULTIPLIER)
        dx, dy, dz = scale_vector(drag, ARROW_SIZE_MULTIPLIER)
        parentModel.model_diagram.quiver(x, y, z, lx, ly, lz, color="green", arrow_length_ratio=0.05, clip_on=False)
        parentModel.model_diagram.quiver(x+lx, y+ly, z+lz, dx, dy, dz, color="red", arrow_length_ratio=0.05, clip_on=False)

    def display(self, parentModel):
        self.display_outline(parentModel)
        self.display_forces(parentModel)

    def get_max_dimension(self):
        x, y, z = self.position
        return max([ abs(x), abs(y), abs(z), abs(x + self.chord) ])

    def choose_interpol_AoA_indices(self, AoA):
        if AoA < self.xfoilData[0][0]:
            return [None, None]
        if AoA > self.xfoilData[-1][0]:
            return [None, None]
        for i in range(0, len(self.xfoilData)):
            a = self.xfoilData[i][0]
            if a == AoA:
                return [i, i]
            if a > AoA:
                return [i-1, i]
            

    def update_forces(self, modelIncidence, airspeed):
        if airspeed == 0:
            self.lift = 0
            self.drag = 0
            self.moment = 0
            return
        
        self.lastCalcModelIncidence = modelIncidence
        self.stalled = False
        AoA = modelIncidence + self.incidence
        if self.inverted: AoA = -AoA

        i1, i2 = self.choose_interpol_AoA_indices(AoA)
        
        if i1 == None: # stall
            self.lift = 0
            self.moment = 0
            self.drag = 0 # use largest cd in whole polar
            for dataPoint in self.xfoilData:
                d = 0.5 * AIR_DENSITY * airspeed**2 * self.S * dataPoint[2]
                if d > self.drag:
                    self.drag = d
            
            self.stalled = True
            return
            
        dataPoint = [AoA, None, None, None]
        
        if i1 == i2:
            dataPoint = self.xfoilData[i1]
        else:
            data1 = self.xfoilData[i1]
            data2 = self.xfoilData[i2]
            ratio = (AoA - data1[0]) / (data2[0] - data1[0])
            
            for i in range(1, 4):
                dataPoint[i] = data1[i] + ratio * (data2[i] - data1[i])

        self.lift = 0.5 * AIR_DENSITY * airspeed**2 * self.S * dataPoint[1]
        self.drag = 0.5 * AIR_DENSITY * airspeed**2 * self.S * dataPoint[2]
        self.moment = 0.5 * AIR_DENSITY * airspeed**2 * self.S * self.chord * dataPoint[3]

        if self.inverted:
            self.lift = -self.lift

    def get_force_vectors(self):
        lift = rotate_point(0, self.lift, self.lastCalcModelIncidence)
        drag = rotate_point(self.drag, 0, self.lastCalcModelIncidence)

        lift = scale_vector(lift, CL_MULTIPLIER)
        drag = scale_vector(drag, CD_MULTIPLIER)
        
        lift = [lift[0], 0, lift[1]]
        drag = [drag[0], 0, drag[1]]
        return [lift, drag]

    def resultant_force(self):
        lift, drag = self.get_force_vectors()
        return add_vectors(lift, drag)

    def resultant_moment(self, cg):
        m = [self.moment, 0, 0]
        origin = self.position.copy()
        origin[0] += self.chord / 4
        m = add_vectors(m, moment_from_force(self.resultant_force(), cg, origin))
        return m

    def update_xfoil_data(self, airspeed):
        mach = get_mach(airspeed)
        reynolds = get_reynolds(self.chord, airspeed)
        self.xfoilData = get_xfoil_data(self.name, self.flapx, self.flapy, self.flapang, reynolds, mach, self.availableFlapAngles)

        

class MassElement:
    def __init__(self, mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz):
        self.mass = mass
        self.position = [x, y, z]
        self.Ixx = Ixx
        self.Iyy = Iyy
        self.Izz = Izz
        self.Ixy = Ixy
        self.Ixz = Ixz
        self.Iyz = Iyz
        weight = [0, 0, -9.81 * mass]

    def update_weight(self, pitch, roll):
        x, z = rotate_point(0, -9.81 * self.mass, pitch)
        z, y = rotate_point(z, 0, -roll)
        self.weight = [x, y, z]
    
    def display(self, parentModel):
        x, y, z = self.position
        parentModel.model_diagram.scatter(x, y, z, marker='o', s=40, color="black")
        wx, wy, wz = scale_vector(self.weight, ARROW_SIZE_MULTIPLIER)
        parentModel.model_diagram.quiver(x, y, z, wx, wy, wz, color="black", arrow_length_ratio=0.05, clip_on=False)

    def resultant_moment(self, cg):
        return moment_from_force(self.weight, cg, self.position)

class ThrustElement:
    def __init__(self, x, y, z, Fx, Fy, Fz):
        self.position = [x, y, z]
        self.force = [Fx, Fy, Fz]

    def resultant_moment(self, cg):
        return moment_from_force(self.force, cg, self.position)

    def display(self, parentModel):
        x, y, z = self.position
        parentModel.model_diagram.scatter(x, y, z, marker='o', s=40, color="brown")
        wx, wy, wz = scale_vector(self.force, ARROW_SIZE_MULTIPLIER)
        parentModel.model_diagram.quiver(x, y, z, wx, wy, wz, color="brown", arrow_length_ratio=0.05, clip_on=False)


class StaticModel:
    def __init__(self, fig=None):
        if fig == None:
            self.model_diagram_fig = plt.figure(figsize=(12,10), layout="constrained")
            self.model_diagram = self.model_diagram_fig.add_subplot(projection = "3d")
        else:
            self.model_diagram_fig = fig[0]
            self.model_diagram = fig[1]
        
        self.aeroElements = []
        self.massElements = []
        self.thrustElements = []
        self.clear_model_diagram()
        self.pitch = 0
        self.roll = 0
        self.yaw = 0
        self.heading = 0
        self.cg = [0, 0, 0]
        self.mass = 0
        self.force = [0, 0, 0]
        self.moment = [0, 0, 0]
        self.airspeed = 0
        self.altitude = 0
        self.Ixx = 0
        self.Iyy = 0
        self.Izz = 0
        self.Ixy = 0
        self.Ixz = 0
        self.Iyz = 0
        self.acc = 0
        self.pitchRate = 0
        self.rollRate = 0
        self.yawRate = 0
        self.simTime = 0

    def get_fig(self):
        return [self.model_diagram_fig, self.model_diagram]
        

    def clear_model_diagram(self):
        self.model_diagram.cla()
        self.model_diagram.set_axis_off()
        r = self.get_max_dimension() * 0.8
        self.model_diagram.set_xlim3d(-r, r)
        self.model_diagram.set_ylim3d(-r, r)
        self.model_diagram.set_zlim3d(-r, r)
        


    def diagram_draw_airfoil(self, name, x, y, z, chord, incidence=0, color="blue", inverted=False):
        invFactor = 1
        if inverted: invFactor = -1
        
        x_data, z_data = get_selig_data(name)
        y_data = []
        for i in range(0, len(z_data)):
            x_data[i], z_data[i] = rotate_point(x_data[i], z_data[i], -incidence * invFactor)
            
            x_data[i] = x + chord * x_data[i]
            z_data[i] = z + chord * z_data[i] * invFactor

            y_data.append(y)

        self.model_diagram.plot(x_data, y_data, z_data, c=color, clip_on=False)
    
    def display_airfoils(self, immediate=True):
        for a in self.aeroElements:
            a.display(self)
        if immediate:
            plt.show(block=False)
            self.model_diagram_fig.canvas.flush_events()

    def display_weights(self, immediate=True):
        for element in self.massElements:
            element.display(self)
        if immediate:
            plt.show(block=False)
            self.model_diagram_fig.canvas.flush_events()

    def display_thrusts(self, immediate=True):
        for element in self.thrustElements:
            element.display(self)
        if immediate:
            plt.show(block=False)
            self.model_diagram_fig.canvas.flush_events()

    def display_resultants(self, immediate=True):
        x, y, z = self.cg
        u, v, w = self.force
        self.model_diagram.scatter(x, y, z, marker='o', s=100, color="purple")
        self.model_diagram.quiver(x, y, z, u * ARROW_SIZE_MULTIPLIER, 0, 0, color="purple", arrow_length_ratio=0.05, clip_on=False)
        self.model_diagram.quiver(x, y, z, 0, v * ARROW_SIZE_MULTIPLIER, 0, color="purple", arrow_length_ratio=0.05, clip_on=False)
        self.model_diagram.quiver(x, y, z, 0, 0, w * ARROW_SIZE_MULTIPLIER, color="purple", arrow_length_ratio=0.05, clip_on=False)
        
        if immediate:
            plt.show(block=False)
            self.model_diagram_fig.canvas.flush_events()

    def redraw_model_diagram(self):
        self.clear_model_diagram()
        self.display_airfoils(False)
        self.display_weights(False)
        self.display_thrusts(False)
        self.display_resultants()
        self.update_pfd()

    def get_max_dimension(self):
        maxDim = 0
        for element in self.aeroElements:
            r = element.get_max_dimension()
            if r > maxDim:
                maxDim = r

        if maxDim == 0:
            return 1
        return maxDim

    def update_xfoil_data(self, airspeed):
        self.airspeed = airspeed
        
        if airspeed == 0:
            return False
        
        for element in self.aeroElements:
            element.update_xfoil_data(airspeed)

    def rolled_incidence(self, i):
        # get difference between pitch and glide path from AoA, accounting for roll
        offset = 0
        while i > 90:
            offset += 180
            i -= 180
        while i < -90:
            offset -=180
            i += 180
        i = math.degrees(math.atan(math.tan(math.radians(i)) * math.cos(math.radians(self.roll)))) + offset
        while i > 180:
            i -= 360
        while i < -180:
            i += 360
        return i

    def unrolled_incidence(self, i):
        # inverse of rolled_incidence()
        offset = 0
        while i > 90:
            offset += 180
            i -= 180
        while i < -90:
            offset -=180
            i += 180
        i = math.degrees(math.atan(math.tan(math.radians(i)) / math.cos(math.radians(self.roll)))) + offset
        while i > 180:
            i -= 360
        while i < -180:
            i += 360
        return i

    def AoA(self):
        return self.unrolled_incidence(self.pitch - self.pathAngle)

    def update_forces(self, incidence, airspeed, pathAngle):
        self.pitch = pathAngle + self.rolled_incidence(incidence)
        self.pathAngle = pathAngle
        
        for element in self.aeroElements:
            vx = airspeed - math.radians(self.yawRate) * (element.position[1] - self.cg[1])
            vy = math.radians(self.rollRate) * (element.position[1] - self.cg[1])
            vy += math.radians(self.pitchRate) * (element.position[0] + element.chord / 4 - self.cg[0])
            localIncidence = incidence + math.degrees(math.atan(vy / vx))
            element.update_forces(localIncidence, math.sqrt(vx**2 + vy**2))
        for element in self.massElements:
            element.update_weight(self.pitch, self.roll)

    def update_cg(self):
        cg = [0, 0, 0]
        self.mass = 0
        for element in self.massElements:
            cg = add_vectors(cg, scale_vector(element.position, element.mass))
            self.mass += element.mass
        self.cg = scale_vector(cg, 1/self.mass)

    def update_inertia(self):
        self.update_cg()
        self.Ixx = 0
        self.Iyy = 0
        self.Izz = 0
        self.Ixy = 0
        self.Ixz = 0
        self.Iyz = 0
        for element in self.massElements:
            position = add_vectors(scale_vector(self.cg, -1), element.position)
            self.Ixx += element.Ixx + element.mass * (position[1]**2 + position[2]**2)
            self.Iyy += element.Iyy + element.mass * (position[0]**2 + position[2]**2)
            self.Izz += element.Izz + element.mass * (position[0]**2 + position[1]**2)
            self.Ixy += element.Ixy + element.mass * position[0] * position[1]
            self.Ixz += element.Ixz + element.mass * position[0] * position[2]
            self.Iyz += element.Iyz + element.mass * position[1] * position[2]

    def update_moment(self):
        self.update_cg()
        self.moment = [0, 0, 0]
        for element in self.aeroElements:
            self.moment = add_vectors(self.moment, element.resultant_moment(self.cg))
        for element in self.massElements:
            self.moment = add_vectors(self.moment, element.resultant_moment(self.cg))
        for element in self.thrustElements:
            self.moment = add_vectors(self.moment, element.resultant_moment(self.cg))

    def update_resultant_force(self):
        self.force = [0, 0, 0]
        for element in self.aeroElements:
            self.force = add_vectors(self.force, element.resultant_force())
        for element in self.massElements:
            self.force = add_vectors(self.force, element.weight)
        for element in self.thrustElements:
            self.force = add_vectors(self.force, element.force)

    def update_everything(self, AoA, airspeed, pathAngle):
        self.update_xfoil_data(airspeed)
        self.update_forces(AoA, airspeed, pathAngle)
        self.update_moment()
        self.update_inertia()
        self.update_resultant_force()

    def is_stalled(self):
        for element in self.aeroElements:
            if element.stalled:
                return True
        return False

    def up_force(self): # earth frame of reference
        return rotate_point(self.force[1], self.force[2], -self.roll)[1]

    def solve_AoA(self, airspeed, pathAngle, acc, tolerance=0.01, fixPitch = False):
        # will fail if stalled when aircraft incidence is 0
        # but it would be a really funky design if it was stalled then but not at other angles
        # so I don't care

        if tolerance == 0:
            print("\nTolerance in solve_AoA() set to 0, will never converge")
        
        self.update_everything(0, airspeed, pathAngle)
        a1 = 0
        a2 = 0
        
        while self.up_force() > self.mass * acc:
            a2 = a1
            a1 -= 1
            if fixPitch: self.update_forces(a1, airspeed, pathAngle - self.rolled_incidence(a1))
            else: self.update_forces(a1, airspeed, pathAngle)
            self.update_resultant_force()
            if self.is_stalled():
                return None
            
        self.update_forces(0, airspeed, pathAngle)
        self.update_resultant_force()
        
        while self.up_force() < self.mass * acc:
            a1 = a2
            a2 += 1
            if fixPitch: self.update_forces(a2, airspeed, pathAngle - self.rolled_incidence(a2))
            else: self.update_forces(a2, airspeed, pathAngle)
            self.update_resultant_force()
            if self.is_stalled():
                return None

        while a2 - a1 > tolerance:
            #self.redraw_model_diagram()
            c = (a1 + a2) / 2
            if fixPitch: self.update_forces(c, airspeed, pathAngle - self.rolled_incidence(c))
            else: self.update_forces(c, airspeed, pathAngle)
            self.update_resultant_force()

            if self.up_force() == self.mass * acc:
                return c
            elif self.up_force() > self.mass * acc:
                a2 = c
            else:
                a1 = c

        return (a1 + a2) / 2


    def graph_pitch_moment_velocity(self, minimum, maximum, numSteps, pathAngle, acc, label=None, fig=None):
        lowest = maximum
        highest = minimum
        if fig == None:
            fig = plt.figure().add_subplot()
            fig.set_xlabel("Airspeed - $ms^{-1}$")
            fig.set_ylabel("Pitch Moment - $Nm$")

        tryVelocities = []
        for i in range(0, numSteps):
            tryVelocities.append(minimum + i * (maximum-minimum) / numSteps)
        
        velocities = []
        moments = []
        for v in tryVelocities:
            self.solve_AoA(v, pathAngle, acc)
            #self.redraw_model_diagram()
            if not self.is_stalled():
                self.update_moment()
                velocities.append(v)
                moments.append(self.moment[0])
                if v < lowest:
                    lowest = v
                if v > highest:
                    highest = v

        fig.plot([lowest, highest], [0, 0], color="black")
        fig.scatter(velocities, moments, label=label, marker=".")
        if label != None:
            fig.legend()
        plt.show(block=False)

    def update_pfd(self):
        update_pfd(self.pitch, self.roll, self.airspeed, self.AoA(), self.altitude, self.force[1] / self.mass / 4, self.heading)

    def simulate_step(self, dt):
        AoA = self.AoA()
        self.update_everything(AoA, self.airspeed, self.pathAngle)

        self.altitude += self.airspeed * math.sin(math.radians(self.pathAngle)) * dt

        u = -math.sin(math.radians(AoA)) * math.cos(math.radians(self.roll))
        v = -math.sin(math.radians(self.roll))
        w = math.cos(math.radians(AoA)) * math.cos(math.radians(self.roll))
        normalForce = self.force[0] * u + self.force[1] * v + self.force[2] * w
        self.pathAngle += math.degrees(normalForce / (self.mass * self.airspeed)) * dt
        #print(u**2 + v**2 + w**2, u, v, w, self.pathAngle, AoA)
        
        vx = self.airspeed * math.cos(math.radians(AoA)) # positive forwards
        vy = self.airspeed * math.sin(math.radians(AoA)) # positive down
        vx -= self.force[0] * dt / self.mass
        vy -= self.force[2] * dt / self.mass
        
        self.airspeed = math.sqrt(vx**2 + vy**2)
        
        angularAcc = get_angular_acceleration(self.moment, self.Ixx, self.Iyy, self.Izz, self.Ixy, self.Ixz, self.Iyz, self.pitchRate, self.rollRate, self.yawRate)
        bodyFramePitchChange = (self.pitchRate * dt + 0.5 * angularAcc[0] * dt**2)
        bodyFrameHeadingChange = self.yawRate * dt + 0.5 * angularAcc[2] * dt**2
        self.pitch += bodyFramePitchChange * math.cos(math.radians(self.roll)) + bodyFrameHeadingChange * math.sin(math.radians(self.roll))
        self.heading += bodyFramePitchChange * math.sin(math.radians(self.roll)) + bodyFrameHeadingChange * math.cos(math.radians(self.roll))
        self.roll += self.rollRate * dt + 0.5 * angularAcc[1] * dt**2
        self.pitchRate += angularAcc[0] * dt
        self.rollRate += angularAcc[1] * dt
        self.yawRate += angularAcc[2] * dt

        while self.pitch > 90 or self.pitch < -90:
            if self.pitch > 90:
                self.pitch = 180 - self.pitch
                self.pathAngle = 180 - self.pathAngle
                self.roll += 180
                self.heading += 180
            if self.pitch < -90:
                self.pitch = -180 - self.pitch
                self.pathAngle = -180 - self.pathAngle
                self.roll += 180
                self.heading += 180
                
        self.heading = self.heading % 360
        
        while self.roll > 180:
            self.roll -= 360
        while self.roll < -180:
            self.roll += 360

        self.simTime += dt

    def update_dynamic_sim_graphs(self, figs, color="black", addLabel = None):
        if self.is_stalled():
            color = "red"
        
        if figs == None:
            altFig = plt.figure().add_subplot()
            altFig.set_xlabel("Time $s$")
            altFig.set_ylabel("Altitude $m$")
            
            pitchFig = plt.figure().add_subplot()
            pitchFig.set_xlabel("Time $s$")
            pitchFig.set_ylabel("Pitch Angle")
            
            rollFig = plt.figure().add_subplot()
            rollFig.set_xlabel("Time $s$")
            rollFig.set_ylabel("Roll Angle")
            
            AoAFig = plt.figure().add_subplot()
            AoAFig.set_xlabel("Time $s$")
            AoAFig.set_ylabel("Angle of Attack")
            
            airspeedFig = plt.figure().add_subplot()
            airspeedFig.set_xlabel("Time $s$")
            airspeedFig.set_ylabel("Airspeed $ms^{-1}$")
        else:
            altFig, pitchFig, rollFig, AoAFig, airspeedFig = figs

        altFig.scatter(self.simTime, self.altitude, color=color, marker=".", label=addLabel)
        pitchFig.scatter(self.simTime, self.pitch, color=color, marker=".", label=addLabel)
        rollFig.scatter(self.simTime, self.roll, color=color, marker=".", label=addLabel)
        AoAFig.scatter(self.simTime, self.AoA(), color=color, marker=".", label=addLabel)

        indicatedAirspeed = self.airspeed * math.cos(math.radians(self.AoA()))
        airspeedFig.scatter([self.simTime, self.simTime], [self.airspeed, indicatedAirspeed], color=color, marker=".", label=addLabel)

        if addLabel != None:
            altFig.legend()
            pitchFig.legend()
            rollFig.legend()
            AoAFig.legend()
            airspeedFig.legend()

        plt.show(block=False)
        return altFig, pitchFig, rollFig, AoAFig, airspeedFig


















class DynamicWing:
    def __init__(self, profile, flapx, flapy, flapang, span, chordEq, dihedralEq, sweepEq, twistEq, reflect, inverted, numElements, x0, y0, z0):
        self.profile = profile
        self.flapx = flapx
        self.flapy = flapy
        self.flapang = flapang
        self.span = span
        self.chordEq = chordEq
        self.dihedralEq = dihedralEq
        self.sweepEq = sweepEq
        self.twistEq = twistEq
        self.reflect = reflect
        self.inverted = inverted
        self.numElements = numElements
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0

    def compile(self, variables):
        elements = []
        numElements = int(evaluate(self.numElements))
        span = evaluate(self.span, variables)
        for i in range(0, numElements):
            dy = (i+0.5) * span / numElements
            var = variables.copy()
            var.append(["y", str(dy)])
            if self.reflect:
                dy = -dy
            flapx = evaluate(self.flapx, var)
            flapy = evaluate(self.flapy, var)
            flapang = evaluate(self.flapang, var)
            chord = evaluate(self.chordEq, var)
            #if chord == 0.3:
            #    print("dynamic flapang:", self.flapang, flapang)
            x = evaluate(self.x0, var) + evaluate(self.sweepEq, var)
            y = evaluate(self.y0, var) + dy
            z = evaluate(self.z0, var) + evaluate(self.dihedralEq, var)
            incidence = evaluate(self.twistEq, var)

            element = AeroElement(self.profile, chord, incidence, span / numElements, flapx, flapy, flapang, x, y, z)
            element.inverted = self.inverted
            elements.append(element)
            
        return elements

class DynamicMass:
    def __init__(self, mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz):
        self.mass = mass
        self.x = x
        self.y = y
        self.z = z
        self.Ixx = Ixx
        self.Iyy = Iyy
        self.Izz = Izz
        self.Ixy = Ixy
        self.Ixz = Ixz
        self.Iyz = Iyz

    def compile(self, variables):
        x = evaluate(self.x, variables)
        y = evaluate(self.y, variables)
        z = evaluate(self.z, variables)
        Ixx = evaluate(self.Ixx, variables)
        Iyy = evaluate(self.Iyy, variables)
        Izz = evaluate(self.Izz, variables)
        Ixy = evaluate(self.Ixy, variables)
        Ixz = evaluate(self.Ixz, variables)
        Iyz = evaluate(self.Iyz, variables)
        mass = evaluate(self.mass, variables)
        return MassElement(mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz)

class DynamicMotor:
    def __init__(self, x, y, z, Fx, Fy, Fz, maxThrust):
        self.x = x
        self.y = y
        self.z = z
        self.Fx = Fx
        self.Fy = Fy
        self.Fz = Fz
        self.maxThrust = maxThrust

    def compile(self, variables):
        x = evaluate(self.x, variables)
        y = evaluate(self.y, variables)
        z = evaluate(self.z, variables)
        Fx = evaluate(self.Fx, variables)
        Fy = evaluate(self.Fy, variables)
        Fz = evaluate(self.Fz, variables)

        if self.maxThrust != None:
            mag = math.sqrt(Fx**2 + Fy**2 + Fz**2)
            maxThrust = evaluate(self.maxThrust, variables)
            if mag > maxThrust:
                Fx = Fx * maxThrust / mag
                Fy = Fy * maxThrust / mag
                Fz = Fz * maxThrust / mag
        
        return ThrustElement(x, y, z, Fx, Fy, Fz)
        
class DynamicModel:
    def __init__(self):
        self.variables = []
        self.wings = []
        self.masses = []
        self.motors = []
        self.fig = None
        self.roll = 0
        self.pitch = 0
        self.yaw = 0 # properly dealing with yaw will be done later
        self.heading = 0
        self.pathAngle = 0
        self.fixPitch = False
        self.acc = 0
        self.airspeed = 0
        self.altitude = 0
        self.pitchRate = 0
        self.rollRate = 0
        self.yawRate = 0
        self.simTime = 0

    def update_state_from(self, other):
        self.pathAngle = other.pathAngle
        self.pitch = other.pitch
        self.roll = other.roll
        self.yaw = other.yaw
        self.acc = other.acc
        self.airspeed = other.airspeed
        self.altitude = other.altitude
        self.pitchRate = other.pitchRate
        self.rollRate = other.rollRate
        self.yawRate = other.yawRate
        self.heading = other.heading
        self.simTime = other.simTime
        

    def load_madm2(self, path):
        file = open(path, "r")
        chunks = file.read().split("}")
        file.close()
        for chunk in chunks:
            if "{" not in chunk:
                continue
            chunkType, chunk = chunk.split("{")
            chunk = chunk.split("\n")
            chunkType = chunkType.strip()
            for i in range(0, len(chunk)):
                if "#" in chunk[i]:
                    chunk[i] = chunk[i][:chunk[i].find("#")]

            if chunkType == "variables":
                for line in chunk:
                    if "=" in line:
                        line = line.split("=")
                        self.variables.append([line[0].strip(), line[1].strip()])

            elif chunkType == "wing":
                profile = ""
                flapx = "0"
                flapy = "0"
                flapang = "0"
                span = "0"
                chord = "0"
                dihedral = "0"
                sweep = "0"
                twist = "0"
                reflect = False
                inverted = False
                numElements = "10"
                x0 = "0"
                y0 = "0"
                z0 = "0"
                
                for line in chunk:
                    if "=" in line:
                        line = line.split("=")
                        line[0] = line[0].strip().lower()
                        line[1] = line[1].strip()
                        if line[0] == "profile":
                            profile = line[1]
                        elif line[0] == "flaphinge":
                            x, y = line[1].split(",")
                            flapx = x.strip()
                            flapy = y.strip()
                        elif line[0] == "flapang":
                            flapang = line[1]
                        elif line[0] == "span":
                            span = line[1]
                        elif line[0] == "chord":
                            chord = line[1]
                        elif line[0] == "dihedral":
                            dihedral = line[1]
                        elif line[0] == "sweep":
                            sweep = line[1]
                        elif line[0] == "twist":
                            twist = line[1]
                        elif line[0] == "reflect":
                            reflect = str_to_bool(line[1])
                        elif line[0] == "inverted":
                            inverted = str_to_bool(line[1])
                        elif line[0] == "numelements":
                            numElements = line[1]
                        elif line[0] == "position":
                            x0, y0, z0 = line[1].split(",")
                            x0 = x0.strip()
                            y0 = y0.strip()
                            z0 = z0.strip()
                
                self.wings.append(DynamicWing(profile, flapx, flapy, flapang, span, chord, dihedral, sweep, twist, reflect, inverted, numElements, x0, y0, z0))

            elif chunkType == "mass":
                mass = "0"
                x = "0"
                y = "0"
                z = "0"
                Ixx = "0"
                Iyy = "0"
                Izz = "0"
                Ixy = "0"
                Ixz = "0"
                Iyz = "0"
                for line in chunk:
                    if "=" in line:
                        line = line.split("=")
                        line[0] = line[0].strip().lower()
                        line[1] = line[1].strip()
                        if line[0] == "mass":
                            mass = line[1]
                        if line[0] == "position":
                            x, y, z = line[1].split(",")
                            x = x.strip()
                            y = y.strip()
                            z = z.strip()
                        if line[0] == "ixx":
                            Ixx = line[1]
                        if line[0] == "iyy":
                            Iyy = line[1]
                        if line[0] == "izz":
                            Izz = line[1]
                        if line[0] == "ixy":
                            Ixy = line[1]
                        if line[0] == "ixz":
                            Ixz = line[1]
                        if line[0] == "iyz":
                            Iyz = line[1]

                self.masses.append(DynamicMass(mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz))

            elif chunkType == "motor":
                mass = "0"
                x = "0"
                y = "0"
                z = "0"
                Fx = "0"
                Fy = "0"
                Fz = "0"
                maxThrust = None
                for line in chunk:
                    if "=" in line:
                        line = line.split("=")
                        line[0] = line[0].strip().lower()
                        line[1] = line[1].strip()
                        if line[0] == "mass":
                            mass = line[1]
                        if line[0] == "position":
                            x, y, z = line[1].split(",")
                            x = x.strip()
                            y = y.strip()
                            z = z.strip()
                        if line[0] == "fx":
                            Fx = line[1]
                        if line[0] == "fy":
                            Fy = line[1]
                        if line[0] == "fz":
                            Fz = line[1]
                        if line[0] == "max":
                            maxThrust = line[1]

                self.motors.append(DynamicMotor(x, y, z, Fx, Fy, Fz, maxThrust))
                
                

    def compile(self):
        static = StaticModel(fig = self.fig)
        self.fig = static.get_fig()
        for wing in self.wings:
            static.aeroElements.extend(wing.compile(self.variables))
        for mass in self.masses:
            static.massElements.append(mass.compile(self.variables))
        for motor in self.motors:
            static.thrustElements.append(motor.compile(self.variables))

        static.pathAngle = self.pathAngle
        static.pitch = self.pitch
        static.roll = self.roll
        static.yaw = self.yaw
        static.pitchRate = self.pitchRate
        static.rollRate = self.rollRate
        static.yawRate = self.yawRate
        static.airspeed = self.airspeed
        static.altitude = self.altitude
        static.acc = self.acc
        static.heading = self.heading
        static.simTime = self.simTime
        static.update_cg()
        return static

    def get_variable_value(self, varName):
        for var in self.variables:
            if varName == var[0]:
                return evaluate(var[1], self.variables)

    def set_variable(self, varName, val):
        for i in range(0, len(self.variables)):
            if varName == self.variables[i][0]:
                self.variables[i][1] = str(val)
                return
        self.variables.append([varName, str(val)])

    def get_moment(self, currentState=False):
        if currentState:
            return self.get_moment_current_state()
        
        static = self.compile()
        success = True
        if self.fixPitch:
            success = static.solve_AoA(self.airspeed, self.pitch, self.acc, fixPitch = True)
        else:
            success = static.solve_AoA(self.airspeed, self.pathAngle, self.acc, fixPitch = False)
        static.update_moment()
        if success == None:
            return None
        return static.moment

    def get_moment_current_state(self):
        static = self.compile()
        static.update_everything(static.AoA(), self.airspeed, self.pathAngle)
        return static.moment

    def optimize_variable_for_moment(self, varName, desiredMoment, momentAxis, tolerance = 0.001):
        negativeCorrelation = False
        m0 = self.get_moment()[momentAxis]
        m1 = m0
        val = self.get_variable_value(varName)
        delta = 0.1

        if abs(desiredMoment - m0) < tolerance/2:
            return m0
        
        while m1 == m0:
            delta = delta * 1.5
            self.set_variable(varName, val+delta)
            m1 = self.get_moment()[momentAxis]
            if m1 == None:
                delta = delta / 10

        v0 = val
        v1 = val + delta
        
        if m1 < m0:
            negativeCorrelation = True
            m0, m1 = [m1, m0]
            v0, v1 = [v1, v0]

        # expanding outer bounds
        delta = abs( (desiredMoment - m0) * (v1 - v0) / (m1 - m0) )
        delta = delta / 2.5

        while m0 > desiredMoment:
            m1 = m0
            v1 = v0
            if negativeCorrelation:
                v0 += delta
            else:
                v0 -= delta
            self.set_variable(varName, v0)
            m0 = self.get_moment()
            if m0 == None:
                return None
            m0 = m0[momentAxis]
        
        while m1 < desiredMoment:
            m0 = m1
            v0 = v1
            if negativeCorrelation:
                v1 -= delta
            else:
                v1 += delta
            self.set_variable(varName, v1)
            m1 = self.get_moment()
            if m1 == None:
                return None
            m1 = m1[momentAxis]

        #converging
        while m1 - m0 > tolerance:
            v = (v0 + v1) / 2
            self.set_variable(varName, v)
            m = self.get_moment()[momentAxis]

            if m > desiredMoment:
                v1 = v
                m1 = m
            elif m < desiredMoment:
                v0 = v
                m0 = m
            else:
                return v
        
        self.set_variable(varName, (v0 + v1) / 2)
        return (v0 + v1) / 2

    def graph_moment_variable(self, axis, varName, minimum, maximum, numSteps, label=None, fig=None, currentState=False):
        original = self.get_variable_value(varName)
        values = []
        moments = []
        highest = minimum
        lowest = maximum
        
        if fig == None:
            fig = plt.figure().add_subplot()
            fig.set_xlabel(varName)
            if axis == 0:
                fig.set_ylabel("Pitch Moment - $Nm$")
            if axis == 1:
                fig.set_ylabel("Roll Moment - $Nm$")
            if axis == 2:
                fig.set_ylabel("Yaw Moment - $Nm$")
        
        for i in range(0, numSteps):
            val = minimum + (maximum - minimum) * i / (numSteps-1)
            self.set_variable(varName, str(val))
            M = self.get_moment(currentState=currentState)
            
            if M != None:
                values.append(val)
                moments.append(M[axis])
                if val < lowest:
                    lowest = val
                if val > highest:
                    highest = val

        fig.plot([lowest, highest], [0, 0], color="black")
        fig.scatter(values, moments, label=label, marker=".")
        
        if label != None:
            fig.legend()
        plt.show(block=False)
        
        self.set_variable(varName, original)

    def quick_draw(self):
        static = self.compile()
        static.update_everything(static.AoA(), self.airspeed, self.pathAngle)
        static.redraw_model_diagram()

    def graph_pitch_moment_velocity(self, minimum, maximum, numSteps, label=None, fig=None):
        self.compile().graph_pitch_moment_velocity(minimum, maximum, numSteps, self.pathAngle, self.acc, label=label, fig=fig)
            
            
            
            
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')

    #import sys
    #sys.exit()

    
    # xfoil in multiprocessing:

    #reynoldsList = get_already_calculated_reynolds("NACA4412", 0.8, 0.5, 0, 0)
    #bulk_run_xfoil("NACA4412", 0.8, 0.5, [-30, -20, -10, 10, 20, 30], reynoldsList, [0, 0.1])





    # testing plots:

    dynamic = DynamicModel()
    dynamic.load_madm2("models/simple tilt.madm2")

    # trim optimization test

    dynamic.airspeed = 10
    dynamic.acc = 0
    dynamic.pathAngle = 0
    print("Optimal tail trim angle:", dynamic.optimize_variable_for_moment("trim", 0, 0))


    # simulation test

    dynamic.set_variable("thrust", "3")
    #dynamic.set_variable("aileronSetting", "0.3")
    #dynamic.set_variable("elevatorSetting", "0.6")
    dynamic.airspeed = 8

    static = dynamic.compile()
    figs = static.update_dynamic_sim_graphs(None)
    while True:
        static.simulate_step(0.05)
        static.update_dynamic_sim_graphs(figs)
        static.simulate_step(0.05)
        static.update_dynamic_sim_graphs(figs)
        static.redraw_model_diagram()


    # control surface animation test

    for i in range(0):
        dynamic.set_variable("flapSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("flapSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("flapSetting", "1")
        dynamic.quick_draw()
        dynamic.set_variable("flapSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("flapSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("flapSetting", "0")
        dynamic.quick_draw()
        
        dynamic.set_variable("aileronSetting", "-0.3")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "-0.6")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "-1")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "-0.6")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "-0.3")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "1")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("aileronSetting", "0")
        dynamic.quick_draw()
        
        dynamic.set_variable("elevatorSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "1")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "0.6")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "0.3")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "0")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "-0.3")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "-0.6")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "-1")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "-0.6")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "-0.3")
        dynamic.quick_draw()
        dynamic.set_variable("elevatorSetting", "0")
        dynamic.quick_draw()
        
        dynamic.set_variable("rotorAngle", "30")
        dynamic.quick_draw()
        dynamic.set_variable("rotorAngle", "60")
        dynamic.quick_draw()
        dynamic.set_variable("rotorAngle", "90")
        dynamic.quick_draw()
        dynamic.set_variable("rotorAngle", "60")
        dynamic.quick_draw()
        dynamic.set_variable("rotorAngle", "30")
        dynamic.quick_draw()
        dynamic.set_variable("rotorAngle", "0")
        dynamic.quick_draw()
    


    """
    # moment - variable graph test:
    
    fig = plt.figure().add_subplot()
    fig.set_xlabel("Elevator Deflection")
    fig.set_ylabel("Pitch Moment - $Nm$")
    
    for v in [8, 10, 12]:
        dynamic.airspeed = v
        dynamic.graph_moment_variable(0, "elevator", -30, 30, 10, label="Airspeed = " + str(v) + "$ms^{-1}$", fig=fig)

    dynamic.airspeed = 10
    plt.pause(5)
    

    # moment - velocity graph test:

    fig = plt.figure().add_subplot()
    fig.set_xlabel("Airspeed - $ms^{-1}$")
    fig.set_ylabel("Pitch Moment - $Nm$")

    for p in [-30, -20, -10, 0, 10, 20, 30]:
        dynamic.set_variable("elevator", str(p))
        dynamic.graph_pitch_moment_velocity(0, 30, 50, label="elevator = " + str(p) + "°", fig=fig)

    


    
    # acceleration & AoA convergence tests:
    airspeed = 10

    
    for acc in range(0, 20):
        print("target a =", acc, "m/s^2\tAoA =", test.solve_AoA(airspeed, 0, acc, fixPitch = False), "°\ta =", round(test.force[2]/test.mass, 5), "m/s^2")
        test.redraw_model_diagram()
        if test.is_stalled():
            break

    print()
    print()

    
    for roll in range(0, 90):
        test.roll = roll
        print("roll angle =", roll, "\tAoA =", test.solve_AoA(airspeed, 0, 0, fixPitch = False))
        test.redraw_model_diagram()
        if test.is_stalled():
            break
        
    for roll in range(0, -90, -1):
        test.roll = roll
        print("roll angle =", roll, "\tAoA =", test.solve_AoA(airspeed, 0, 0, fixPitch = False))
        test.redraw_model_diagram()
        if test.is_stalled():
            break

    

    for ang in range(0, 91, 10):
        dynamic.set_variable("rotorAngle", str(ang))
        stat = dynamic.compile()
        stat.update_everything(0, 10, 0)
        stat.redraw_model_diagram()

    dynamic.set_variable("rotorAngle", "0")
    stat = dynamic.compile()
    stat.solve_AoA(dynamic.airspeed, dynamic.pathAngle, dynamic.acc)
    dynamic.pitch = stat.pitch
    
    dynamic.graph_moment_variable(0, "rotorAngle", 0, 90, 10, currentState=True)
    dynamic.graph_moment_variable(1, "rotorAngle", 0, 90, 10, currentState=True)
    dynamic.graph_moment_variable(2, "rotorAngle", 0, 90, 10, currentState=True)
    """
    
    
