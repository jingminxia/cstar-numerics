# -*- coding: utf-8 -*-
from firedrake import *
from defcon import *
from petsc4py import PETSc
import numpy as np

# 3d directors in 2d domain
k = Constant(1) #defect type
theta = Constant(pi/3) #c angle
sigma0 = Constant(2*pi/1) #chirality, pitch = 2*pi/q0
a = Constant(-5*2)
b = Constant(0)
c = Constant(5*2)
K1 = Constant(0.01)
K2 = Constant(0.01)
l = Constant(30)
lambda1 = Constant(1e-5)
lambda2 = Constant(1e-5)

class SmecticProblem(BifurcationProblem):
    def mesh(self, comm):
        base = RectangleMesh(60, 30, 2, 1, diagonal='crossed', comm=comm)
        base.coordinates.dat.data[:,0] -= 1
        self.CG = FunctionSpace(base, "CG", 3)

        return base

    def function_space(self, mesh):
        U = FunctionSpace(mesh, "CG", 3)
        V = FunctionSpace(mesh, "CG", 2)
        Z = MixedFunctionSpace([U, V, V, V, V, V])
        print("Z.dim(): %s %s" % (Z.dim(), [Z.sub(i).dim() for i in range(6)]))

        return Z

    def parameters(self):
        q = Constant(0)
        W = Constant(0)
        return [(q, "q", r"$q$"),
                (W, "W", "anchorweight")]

    def energy(self, z, params):
        q = params[0]
        W = params[1] #larger W gives better alignment of the boundary conditions
        (u, d1,d2,d3,d4,d5) = split(z)

        I = as_matrix([[1,0,0],[0,1,0],[0,0,1]])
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

        return E

    def lagrangian(self, z, params):
        E = self.energy(z, params) 
        return E

    def residual(self, z, params, w):
        L = self.lagrangian(z, params)
        h = avg(CellDiameter(z.function_space().mesh()))
        s = FacetNormal(z.function_space().mesh())
        (u,_,_,_,_,_) = split(z)
        (v,_,_,_,_,_) = split(w)
        F = derivative(L, z, w) + h**(-3)*inner(jump(grad(u),s), jump(grad(v),s))*dS
        return F

    def boundary_conditions(self, Z, params):
        x = SpatialCoordinate(Z.mesh())
        Qtilt = as_vector([sin(theta)**2*cos(-sigma0*x[1])**2-1/3,cos(theta)*sin(theta)*cos(-sigma0*x[1]), sin(theta)**2*sin(-sigma0*x[1])*cos(-sigma0*x[1]), cos(theta)**2-1/3,cos(theta)*sin(theta)*sin(-sigma0*x[1])])
        bc1 = DirichletBC(Z.sub(1), Qtilt[0], [1,2,3,4])
        bc2 = DirichletBC(Z.sub(2), Qtilt[1], [1,2,3,4])
        bc3 = DirichletBC(Z.sub(3), Qtilt[2], [1,2,3,4])
        bc4 = DirichletBC(Z.sub(4), Qtilt[3], [1,2,3,4])
        bc5 = DirichletBC(Z.sub(5), Qtilt[4], [1,2,3,4])
        #bc1 = DirichletBC(Z.sub(1), Constant(-1/3), [3,4])
        #bc2 = DirichletBC(Z.sub(2), Constant(0), [3,4])
        #bc3 = DirichletBC(Z.sub(3), Constant(0), [3,4])
        #bc4 = DirichletBC(Z.sub(4), Constant(2/3), [3,4])
        #bc5 = DirichletBC(Z.sub(5), Constant(0), [3,4])
        bc = [bc1,bc2,bc3,bc4,bc5]
        return bc

    def functionals(self):
        def energy(z, params):
            return assemble(self.energy(z, params))
        return [
                (energy, "energy", r"$E(u, d)$"),
               ]

    def number_initial_guesses(self, params):
        return 1

    def initial_guess(self, Z, params, n):
        q = params[0]
        z = Function(Z)
        lu = {"ksp_type": "preonly",
              "pc_type": "lu",
              "pc_factor_mat_solver_type": "mumps",
              "mat_mumps_icntl_14": 200}
        x,y = SpatialCoordinate(Z.mesh())
        r = sqrt(x**2+y**2)
        Qtilt = as_vector([sin(theta)**2*cos(-sigma0*y)**2-1/3,cos(theta)*sin(theta)*cos(-sigma0*y), sin(theta)**2*sin(-sigma0*y)*cos(-sigma0*y), cos(theta)**2-1/3,cos(theta)*sin(theta)*sin(-sigma0*y)])

        z.split()[0].project(sin(q*y), solver_parameters=lu)
        z.split()[1].interpolate(Qtilt[0])
        z.split()[2].interpolate(Qtilt[1])
        z.split()[3].interpolate(Qtilt[2])
        z.split()[4].interpolate(Qtilt[3])#y-vertical director
        z.split()[5].interpolate(Qtilt[4])
        return z

    def number_solutions(self, params):
        return float("inf")

    def solver_parameters(self, params, task, **kwargs):
        if isinstance(task, DeflationTask):
            damping = 0.9
            maxits = 500
        else:
            damping = 0.9
            maxits = 500

        params = {
            "snes_max_it": maxits,
            "snes_atol": 1.0e-8,
            "snes_rtol": 1.0e-14,
            "snes_monitor": None,
            "snes_linesearch_type": "l2",
            "snes_linesearch_monitor": None,
            "snes_linesearch_maxstep": 1.0,
            "snes_linesearch_damping": damping,
            "snes_converged_reason": None,
            "mat_type": "aij",
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "mat_mumps_icntl_14": 200,
            "mat_mumps_icntl_24": 1,
            "mat_mumps_icntl_13": 1
        }
        return params

    def save_pvd(self, z, pvd, params):
        mesh = z.function_space().mesh()
        x,y = SpatialCoordinate(mesh)
        r = sqrt(x**2+y**2)

        (u, d1,d2,d3,d4,d5) = z.split()
        uv = project(u, self.CG)
        uv.rename("density variation")

        #visualize the director
        Q = interpolate(as_tensor(((d1, d2, d3), (d2, d4, d5), (d3, d5, -d1-d4))), TensorFunctionSpace(mesh, "CG", 1, shape=(3,3)))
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

        angle = Function(FunctionSpace(mesh,"CG",1)).interpolate(acos(abs(dot(n,as_vector([0,1,0])))/(sqrt(dot(n,n))))*180/pi)
        angle.rename("theta")
        pvd.write(uv, n, s, beta, angle)

    def monitor(self, params, branchid, solution, functionals):
        filename = "output/pvd/q-%s/solution-%d.pvd" % (params[0], branchid)
        pvd = File(filename, comm=solution.function_space().mesh().comm)
        self.save_pvd(solution, pvd, params)
        print("Wrote to %s" % filename)

    def compute_stability(self, params, branchid, z, hint=None):
        Z = z.function_space()
        trial = TrialFunction(Z)
        test  = TestFunction(Z)

        bcs = self.boundary_conditions(Z, params)
        comm = Z.mesh().mpi_comm()

        F = self.residual(z, [Constant(p) for p in params], test)
        J = derivative(F, z, trial)

        # Build the LHS matrix
        A = assemble(J, bcs=bcs, mat_type="aij")
        A = A.M.handle

        pc = PETSc.PC().create(comm)
        pc.setOperators(A)
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        pc.setUp()

        F = pc.getFactorMatrix()
        (neg, zero, pos) = F.getInertia()

        print("Inertia: (-: %s, 0: %s, +: %s)" % (neg, zero, pos))
        expected_dim = 0

        # Nocedal & Wright, theorem 16.3
        if neg == expected_dim:
            is_stable = True
        else:
            is_stable = False

        d = {"stable": (neg, zero, pos)}
        return d

if __name__ == "__main__":
    dc = DeflatedContinuation(problem=SmecticProblem(), teamsize=3, verbose=True, profile=False, clear_output=True, logfiles=False)
    dc.run(values={"q": 10*pi, "W": 0}, freeparam="W")
