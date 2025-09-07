from firedrake import *
import numpy as np
# implement on 2d disc

k = Constant(1) #defect type
theta = Constant(pi/3) #c angle
sigma0 = Constant(2*pi/2) #chirality, pitch = 2*pi/q0
a = Constant(-5*2)
b = Constant(0)
c = Constant(5*2)
K1 = Constant(0.01)
K2 = Constant(0.01)
l = Constant(10)
lambda1 = Constant(1e-5)
lambda2 = Constant(1e-5)

q = Constant(8*pi)

mesh = Mesh("circle.msh")
U = FunctionSpace(mesh, "CG", 3)
V = FunctionSpace(mesh, "CG", 2)
Z = MixedFunctionSpace([U, V, V, V, V, V])
print("Z.dim(): %s %s" % (Z.dim(), [Z.sub(i).dim() for i in range(6)]))
z = Function(Z)

#bc
x,y = SpatialCoordinate(Z.mesh())
r = sqrt(x**2+y**2)
alpha = atan_2(y,x)
nIC = as_vector([cos(theta)*cos(k*alpha)-sin(theta)*cos(sigma0*r)*sin(k*alpha),
                cos(theta)*sin(k*alpha)+sin(theta)*cos(sigma0*r)*cos(k*alpha),
                sin(theta)*sin(sigma0*r)])
qIC = as_vector([nIC[0]**2-1/3, nIC[0]*nIC[1], nIC[0]*nIC[2],nIC[1]**2-1/3,nIC[1]*nIC[2]])
bc1 = DirichletBC(Z.sub(1), qIC[0],"on_boundary")#.apply(z)
bc2 = DirichletBC(Z.sub(2), qIC[1],"on_boundary")#.apply(z)
bc3 = DirichletBC(Z.sub(3), qIC[2],"on_boundary")#.apply(z)
bc4 = DirichletBC(Z.sub(4), qIC[3],"on_boundary")#.apply(z)
bc5 = DirichletBC(Z.sub(5), qIC[4],"on_boundary")#.apply(z)
bcs = [bc1,bc2,bc3,bc4,bc5]

#initial guess
lu = {"ksp_type": "preonly",
      "pc_type": "lu",
      "pc_factor_mat_solver_type": "mumps",
      "mat_mumps_icntl_14": 200}
uIC = sin(8*pi*r)
z.split()[0].project(uIC, solver_parameters=lu)
z.split()[1].interpolate(qIC[0])
z.split()[2].interpolate(qIC[1])
z.split()[3].interpolate(qIC[2])
z.split()[4].interpolate(qIC[3])
z.split()[5].interpolate(qIC[4])

I = as_matrix([[1,0,0],[0,1,0],[0,0,1]])
(u, d1,d2,d3,d4,d5) = split(z)
E = (
    + a/2 * u**2 * dx
    + b/3 * u**3 * dx
    + c/4 * u**4 * dx
    + K1/4 * ((grad(d1)[0]+grad(d2)[1])**2+(grad(d2)[0]+grad(d4)[1])**2+(grad(d3)[0]+grad(d5)[1])**2 )* dx
    + K2/4 * (
	(grad(d3)[1]+2*sigma0*d1)**2 +(grad(d5)[1]+2*sigma0*d2)**2 + (-grad(d1+d4)[1]+2*sigma0*d3)**2
	+(-grad(d3)[0]+2*sigma0*d2)**2+(-grad(d5)[0]+2*sigma0*d4)**2+(grad(d1+d4)[0]+2*sigma0*d5)**2
	+(grad(d2)[0]-grad(d1)[1]+2*sigma0*d3)**2+(grad(d4)[0]-grad(d2)[1]+2*sigma0*d5)**2+(grad(d5)[0]-grad(d3)[1]+2*sigma0*(-d1-d4))**2
	) * dx #chirality
    - l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+d1*d4) *dx
    - l/3*(2*d2*d3*d5+d2**2*d4+d2**2*d1-d3**2*d4-d5**2*d1-d1**2*d4-d4**2*d1)*dx
    + l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+d1*d4)**2*dx
    + lambda1 * (div(grad(u)) + q**2*u)**2 * dx
    + lambda2 * ((d1+1/3)*grad(grad(u))[0,0]+2*d2*grad(grad(u))[0,1]+(d4+1/3)*grad(grad(u))[1,1] + q**2*u*cos(theta)**2)**2 * dx
    )

L = E
test = TestFunction(Z)
trial = TrialFunction(Z)
h = avg(CellDiameter(z.function_space().mesh()))
s = FacetNormal(z.function_space().mesh())
(u,_,_,_,_,_) = split(z)
(v,_,_,_,_,_) = split(test)
F = derivative(L, z, test) + h**(-3)*inner(jump(grad(u),s), jump(grad(v),s))*dS
J = derivative(F, z, trial)

params = {
    "snes_max_it": 500,
    "snes_atol": 1.0e-8,
    "snes_rtol": 1.0e-14,
    "snes_monitor": None,
    "snes_linesearch_type": "l2",
    "snes_linesearch_monitor": None,
    "snes_linesearch_maxstep": 1.0,
    "snes_linesearch_damping": 1.0,
    "snes_converged_reason": None,
    "mat_type": "aij",
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_14": 200,
    "mat_mumps_icntl_24": 1,
    "mat_mumps_icntl_13": 1
}

nvproblem = NonlinearVariationalProblem(F, z, bcs=bcs, J=J)
nvsolver  = NonlinearVariationalSolver(nvproblem, solver_parameters=params)
nvsolver.solve()

#output
(u_, d1_,d2_,d3_,d4_,d5_) = z.split()
uv = project(u_, U)
uv.rename("density variation")
#visualize the director
Q = interpolate(as_tensor(((d1_, d2_, d3_), (d2_, d4_, d5_), (d3_, d5_, -d1_-d4_))), TensorFunctionSpace(mesh, "CG", 1, shape=(3,3)))
eigs, eigv = np.linalg.eigh(np.array(Q.vector()))
beta = 1- 6*(tr(Q*Q*Q))**2 / (tr(Q*Q))**3
beta = interpolate(beta, FunctionSpace(mesh, "CG", 1))
beta.rename("biaxiality-parameter")
s = Function(FunctionSpace(mesh, "CG", 1))
s.interpolate(sqrt(3/2*tr(Q*Q)))
s.rename("order-parameter")
n = Function(VectorFunctionSpace(mesh, "CG", 1, dim=3))
n.vector()[:,:] = eigv[:,:,2]
n.rename("director")
angle = Function(FunctionSpace(mesh,"CG",1)).interpolate(acos(abs(dot(n,as_vector([x/r,y/r,0])))/(sqrt(dot(n,n))))*180/pi)
angle.rename("theta")
filename = "output/q-%s-solution.pvd" % q
pvd = File(filename)
pvd.write(uv, n, s, beta, angle)
print("Wrote to %s" % filename)
