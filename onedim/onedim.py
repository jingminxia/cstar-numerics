# -*- coding: utf-8 -*-
from firedrake import *
from defcon import *
from petsc4py import PETSc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
# One dimensional model for smC*

theta = Constant(pi/3) #c angle #smA with 0 value
a = Constant(-5*2)
b = Constant(0)
c = Constant(5*2)
K1 = Constant(0.01)
K2 = Constant(0.01)
l = Constant(10)
sigma0 = Constant(2*pi/1) #chirality
#sigma0 = Constant(0) # no chirality
lambda1 = Constant(1e-4)
lambda2 = Constant(1e-4)
e1 = Constant(0.1)
eps = Constant(0.8)

class SmecticProblem(BifurcationProblem):
    def mesh(self, comm):
        self.N = 100
        base = IntervalMesh(self.N, length_or_left=0, right=1, comm=comm)
        #base = PeriodicIntervalMesh(self.N, length=1, comm=comm)
        self.CG = FunctionSpace(base, "CG", 3)
        return base

    def function_space(self, mesh):
        U = FunctionSpace(mesh, "CG", 3)
        V = FunctionSpace(mesh, "CG", 2)
        #V = VectorFunctionSpace(mesh, "CG", 2, dim=5)
        Z = MixedFunctionSpace([U, V, V, V, V, V])
        print("Z.dim(): %s %s" % (Z.dim(), [Z.sub(i).dim() for i in range(6)]))

        return Z

    def parameters(self):
        q = Constant(0)
        W = Constant(0)
        e_strength = Constant(0)
        return [(q, "q", r"$q$"),
                (W, "W", "anchorweight"),
                (e_strength, "e_strength", r"$w_e$")]

    def energy(self, z, params):
        q = params[0]
        W = params[1] #larger W gives better alignment of the boundary conditions
        e_strength = params[2] #strength of electric field

        (u, d1,d2,d3,d4,d5) = split(z)
        E = (
            + K1/4 * (grad(d1)**2+grad(d2)**2+grad(d3)**2)*dx
            + K2/4 * (8*sigma0**2*d3**2+4*sigma0*d3*grad(d2)[0]+inner(grad(d2),grad(d2))
                +8*sigma0**2*d2**2-4*sigma0*d2*grad(d3)[0]+inner(grad(d3),grad(d3))
                +8*sigma0**2*d5**2+4*sigma0*d5*grad(d4)[0]+inner(grad(d4),grad(d4))
                +4*sigma0*d5*(grad(d1)[0]+grad(d4)[0])+inner(grad(d1)+grad(d4),grad(d1)+grad(d4))
                +8*sigma0**2*d1**2-4*sigma0*d1*grad(d5)[0]+2*inner(grad(d5),grad(d5))
                +8*sigma0**2*d4**2-8*sigma0*d4*grad(d5)[0] + 8*sigma0**2*d1*d4)*dx
            - l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+d1*d4) *dx
            - l/3*(2*d2*d3*d5+d2**2*d4+d2**2*d1-d3**2*d4-d5**2*d1-d1**2*d4-d4**2*d1)*dx
            + l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+inner(d1,d4))**2*dx
            + (a/2*u**2 +b/3*u**3 +c/4*u**4)*dx
            + lambda1 * (grad(grad(u))[0,0] + q**2*u)**2*dx
            + lambda2 * (grad(grad(u))[0,0]*(d1+1/3) + q**2*u*cos(theta)**2)**2*dx
            #+ e1 * e_strength * grad(d3)[0]*dx - eps * e_strength**2 * (-d1-d4)*dx#upward electric field
            #- e1 * grad(d3)[0]*dx - eps * (-d1-d4)*dx#downward electric field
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
        Qtilt = as_vector([cos(theta)**2-1/3,cos(theta)*sin(theta)*sin(-sigma0*x[0]),cos(theta)*sin(theta)*cos(-sigma0*x[0]),sin(theta)**2*sin(-sigma0*x[0])**2-1/3, sin(theta)**2*sin(-sigma0*x[0])*cos(-sigma0*x[0])])
        #Qtilt = as_vector([cos(theta)**2-1/3,0,cos(theta)*sin(theta),-1/3,0])#for upward E
        #Qtilt = as_vector([cos(theta)**2-1/3,0,-cos(theta)*sin(theta),-1/3,0])#for downward E
        bc1 = DirichletBC(Z.sub(1), Qtilt[0], [1,2])
        bc2 = DirichletBC(Z.sub(2), Qtilt[1], [1,2])
        bc3 = DirichletBC(Z.sub(3), Qtilt[2], [1,2])
        bc4 = DirichletBC(Z.sub(4), Qtilt[3], [1,2])
        bc5 = DirichletBC(Z.sub(5), Qtilt[4], [1,2])
        return [bc1,bc2,bc3,bc4,bc5]

    def functionals(self):
        def energy(z, params):
            return assemble(self.energy(z, params))

        def thetaAtHalf(z, params):
            mesh = z.function_space().mesh()
            (_, d1,d2,d3,d4,d5) = z.split()
            Q = interpolate(as_tensor(((d1, d2, d3), (d2, d4, d5), (d3, d5, -d1-d4))), TensorFunctionSpace(mesh, "CG", 1, shape=(3,3)))
            eigs, eigv = np.linalg.eigh(np.array(Q.vector()))
            n = Function(VectorFunctionSpace(mesh, "CG", 1, dim=3))
            n.vector()[:,:] = eigv[:,:,2]
            cal_theta = Function(FunctionSpace(mesh,"CG",1)).interpolate(acos(abs(dot(n,as_vector([1,0,0])))/(sqrt(dot(n,n))))*180/pi)
            return cal_theta.dat.data_ro[50]

        def k1_energy(z,params):
            (_, d1,d2,d3,d4,d5) = split(z)
            q = params[0]
            j = assemble(+ K1/4 * (grad(d1)**2+grad(d2)**2+grad(d3)**2)*dx)
            return j
        def k2_energy(z,params):
            (_, d1,d2,d3,d4,d5) = split(z)
            j = assemble(
                + K2/4 * (8*sigma0**2*d3**2+4*sigma0*d3*grad(d2)[0]+inner(grad(d2),grad(d2))
                +8*sigma0**2*d2**2-4*sigma0*d2*grad(d3)[0]+inner(grad(d3),grad(d3))
                +8*sigma0**2*d5**2+4*sigma0*d5*grad(d4)[0]+inner(grad(d4),grad(d4))
                +4*sigma0*d5*(grad(d1)[0]+grad(d4)[0])+inner(grad(d1)+grad(d4),grad(d1)+grad(d4))
                +8*sigma0**2*d1**2-4*sigma0*d1*grad(d5)[0]+2*inner(grad(d5),grad(d5))
                +8*sigma0**2*d4**2-8*sigma0*d4*grad(d5)[0] + 8*sigma0**2*d1*d4)*dx
                    )
            return j
        def bulk_energy(z,params):
            (_, d1,d2,d3,d4,d5) = split(z)
            j = assemble(
                - l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+d1*d4) *dx
                - l/3*(2*d2*d3*d5+d2**2*d4+d2**2*d1-d3**2*d4-d5**2*d1-d1**2*d4-d4**2*d1)*dx
                + l/2*(d1**2+d2**2+d3**2+d4**2+d5**2+inner(d1,d4))**2*dx
                    )
            return j
        def smbulk_energy(z,params):
            (u, _,_,_,_,_) = split(z)
            j = assemble(
                + (a/2*u**2 +b/3*u**3 +c/4*u**4)*dx
                    )
            return j

        def lambda1Energy(z, params):
            (u, _,_,_,_,_) = split(z)
            q = params[0]
            j = assemble(lambda1 * (div(grad(u))+q**2*u)**2*dx )
            return j
        def lambda2Energy(z, params):
            (u, d1,d2,d3,d4,d5) = split(z)
            q = params[0]
            j = assemble(
                + lambda2 * (grad(grad(u))[0,0]*(d1+1/3) + q**2*u*cos(theta)**2)**2*dx
                    )
            return j
        def elecEnergy(z, params):
            (_,d1,d2,d3,d4,d5) = split(z)
            j = assemble(
                + e1 * grad(d3)[0]*dx - eps * (-d1-d4)*dx
                #+ e1 * grad(d2)[0]*dx - eps * (d4)*dx
                    )
            return j

        return [
                (energy, "energy", r"$E(u, d)$"),
                (k1_energy, "k1_energy", r"$E_{div}(d)$"),
                (k2_energy, "k2_energy", r"$E_{twist}(d)$"),
                (bulk_energy, "bulk_energy", r"$E_b(d)$"),
                (smbulk_energy, "smbulk_energy", r"$E_b(u)$"),
                (lambda1Energy, "lambda1Energy", r"$E_1$"),
                (lambda2Energy, "lambda2Energy", r"$E_2$"),
                #(elecEnergy, "elecEnergy", r"$E_e$"),
                (thetaAtHalf, "thetaAtHalf", r"$\theta|_{x=0.5}$"),
               ]

    def number_initial_guesses(self, params):
        return 1

    def initial_guess(self, Z, params, n):
        z = Function(Z)
        q = params[0]
        lu = {"ksp_type": "preonly",
              "pc_type": "lu",
              "pc_factor_mat_solver_type": "mumps",
              "mat_mumps_icntl_14": 200}
        x = SpatialCoordinate(Z.mesh())

        z.split()[0].project(sin(q*x[0]), solver_parameters=lu)
        z.split()[1].interpolate(cos(theta)**2-1/3)
        #z.split()[2].interpolate(cos(theta)*sin(theta)*sin(-sigma0*x[0]))
        z.split()[2].interpolate(Constant(0))
        z.split()[3].interpolate(cos(theta)*sin(theta))#*cos(-sigma0*x[0]))#upward E
        #z.split()[3].interpolate(-cos(theta)*sin(theta))#*cos(-sigma0*x[0]))#downward E
        #z.split()[4].interpolate(sin(theta)**2*sin(-sigma0*x[0])**2-1/3)
        z.split()[4].interpolate(Constant(-1/3))
        #z.split()[5].interpolate(sin(theta)**2*sin(-sigma0*x[0])*cos(-sigma0*x[0]))
        z.split()[5].interpolate(Constant(0))
        return z

    def number_solutions(self, params):
        return float("inf")

    def solver_parameters(self, params, task, **kwargs):
        if isinstance(task, DeflationTask):
            damping = 0.9
            maxits = 500
        else:
            damping = 0.5
            maxits = 500

        params = {
            "snes_max_it": maxits,
            "snes_atol": 1.0e-8,
            "snes_rtol": 1.0e-16,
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
        x = SpatialCoordinate(mesh)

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
        divQ = Function(VectorFunctionSpace(mesh, "CG",1,dim=3)).interpolate(as_vector([grad(d1)[0],grad(d2)[0],grad(d3)[0]]))
        divQ.rename("divQ")

        angle_to_x = Function(FunctionSpace(mesh,"CG",1)).interpolate(acos(abs(dot(n,as_vector([1,0,0])))/(sqrt(dot(n,n))))*180/pi)
        angle_to_x.rename("theta")
        cal_phi = atan_2(abs(n.sub(1)),abs(n.sub(2)))*180/pi
        phi = Function(FunctionSpace(mesh,"CG",1)).interpolate(conditional(x[0]<=0.5, cal_phi, 180-cal_phi))
        phi.rename("phi")

        pvd.write(uv, n, angle_to_x, phi, s, beta, divQ)

    def save_figs(self, z, filename, params):
        mesh = z.function_space().mesh()
        x = SpatialCoordinate(mesh)
        coords = Function(FunctionSpace(mesh,"CG",1)).interpolate(x[0]).dat.data_ro
        (u, d1,d2,d3,d4,d5) = z.split()
        uv = project(u, FunctionSpace(mesh,"CG",1))
        Q = interpolate(as_tensor(((d1, d2, d3), (d2, d4, d5), (d3, d5, -d1-d4))), TensorFunctionSpace(mesh, "CG", 1, shape=(3,3)))
        eigs, eigv = np.linalg.eigh(np.array(Q.vector()))
        n = Function(VectorFunctionSpace(mesh, "CG", 1, dim=3))
        n.vector()[:,:] = eigv[:,:,2]
        angle_to_x = Function(FunctionSpace(mesh,"CG",1)).interpolate(acos(abs(dot(n,as_vector([1,0,0])))/(sqrt(dot(n,n))))*180/pi)
        cal_phi = atan_2(abs(n.sub(1)),abs(n.sub(2)))*180/pi
        phi = Function(FunctionSpace(mesh,"CG",1)).interpolate(conditional(x[0]<=0.5, cal_phi, 180-cal_phi))

        # render the plot
        fig = plt.figure()
        #plt.subplots_adjust(left=0.1, right=0.9, top=0.98, bottom=0.05)
        # subplot for tilt angle
        plt.subplot(3,1,1)
        plt.plot(coords, angle_to_x.dat.data_ro, 'r', linewidth=4)
        plt.xlabel(r'$x$', fontsize=18)
        plt.xticks([0,0.25,0.5,0.75,1.0],fontsize=18)
        plt.yticks([57,58,59,60,61],[r"$57^\circ$",r"$58^\circ$",r"$59^\circ$",r"$60^\circ$",r"$61^\circ$"],fontsize=18)
        plt.ylabel(r'$\theta$', fontsize=18)
        # subplot of phi from z-axis to y-axis
        plt.subplot(3,1,2)
        #phi = np.arctan2(np.abs(n.sub(1).dat.data_ro), np.abs(n.sub(2).dat.data_ro))*180/pi
        plt.plot(coords, phi.dat.data_ro, 'k', linewidth=4)
        plt.xlabel(r'$x$', fontsize=18)
        plt.xticks([0,0.25,0.5,0.75,1.0],fontsize=18)
        plt.yticks([0,90,180],[r"$0$",r"$90^\circ$",r"$180^\circ$"],fontsize=18)
        plt.ylabel(r'$\phi$', fontsize=18)
        #plt.tick_params(axis='x', which='both', left=False, right=True, labelleft=False, labelright=True)
        plt.subplot(3,1,3)
        #phi = np.arctan2(np.abs(n.sub(1).dat.data_ro), np.abs(n.sub(2).dat.data_ro))*180/pi
        plt.plot(coords, uv.dat.data_ro, 'b', linewidth=4)
        plt.xlabel(r'$x$', fontsize=18)
        plt.xticks([0,0.25,0.5,0.75,1.0],fontsize=18)
        plt.yticks([-1.1,-0.5,0,0.5,1.1],[r"$-1.1$",r"$-0.5$",r"$0$", r"$0.5$", r"$1.1$"],fontsize=18)
        plt.ylabel(r'$\delta\rho$', fontsize=18)
        #fig.tight_layout()
        fig.set_size_inches(w=12,h=30)
        fig.savefig(filename)
        plt.clf()

    def monitor(self, params, branchid, solution, functionals):
        filename = "output/pvd/q-%s-estrength-%s/solution-%d.pvd" % (params[0], params[2], branchid)
        pvd = File(filename, comm=solution.function_space().mesh().comm)
        self.save_pvd(solution, pvd, params)
        print("Wrote to %s" % filename)
        os.makedirs('./output/figs/estrength-%s-q-%s/b-%d' % (params[2], params[0], branchid))
        filename = 'output/figs/estrength-%s-q-%s/b-%d/solution.png' % (params[2], params[0], branchid)
        self.save_figs(solution, filename, params)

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
    dc = DeflatedContinuation(problem=SmecticProblem(), teamsize=1, verbose=True, profile=False, clear_output=True, logfiles=False)
    dc.run(values={"q": 12*pi, "W": 0, "e_strength": linspace(1,2,11)}, freeparam="e_strength")
