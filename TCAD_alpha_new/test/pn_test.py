import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, coo_matrix
from scipy.sparse.linalg import spsolve

class PnSolver2DFDM:
    def __init__(self, mesher):
        """
        يربط كود الـ FDM الأصلي بالـ Mesher الخاص بك.
        يفترض أن ratio = 1 (dx و dy ثابتين).
        """
        # ==========================================
        # 1. Mesh 2D setup (Extracted from Mesher)
        # ==========================================
        self.Nx = len(mesher.x_lines)
        self.Ny = len(mesher.y_lines)
        self.N_unk = self.Nx * self.Ny
        
        self.x = np.array(mesher.x_lines)
        self.y = np.array(mesher.y_lines)
        
        # الاعتماد على أول خطوة باعتبار أن ratio = 1
        self.dx = self.x[1] - self.x[0] if self.Nx > 1 else 1e-9
        self.dy = self.y[1] - self.y[0] if self.Ny > 1 else 1e-9

        # ==========================================
        # 2. Constants
        # ==========================================
        self.q = 1.602e-19
        self.k_B = 1.381e-23
        self.T = 300
        self.VT = self.k_B * self.T / self.q

        self.eps0 = 8.854e-12
        self.eps_si = 11.7 * self.eps0

        self.ni = 1.5e16
        self.tau = 1e-7

        # ==========================================
        # 3. Doping and Mobility Vectors (Mapped from nodes)
        # ==========================================
        self.C_net_col = np.zeros(self.N_unk)
        self.mu_n_col = np.zeros(self.N_unk)
        self.mu_p_col = np.zeros(self.N_unk)
        
        for node in mesher.nodes:
            idx = node['id']
            doping_val = node['doping']
            self.C_net_col[idx] = doping_val
            
            # تحديد الـ Mobility بناءً على إشارة التطعيم زي اللوجيك الأصلي
            if doping_val < 0: # P-side
                self.mu_n_col[idx] = 760e-4
                self.mu_p_col[idx] = 230e-4
            else:              # N-side
                self.mu_n_col[idx] = 1180e-4
                self.mu_p_col[idx] = 410e-4

        # Einstein Relation
        self.Dn_vector_col = self.mu_n_col * self.VT
        self.Dp_vector_col = self.mu_p_col * self.VT
        
        # استخراج NA و ND من الأطراف لضبط الشروط الحدية
        self.NA = np.abs(self.C_net_col[0])              # Left side (P)
        self.ND = np.abs(self.C_net_col[self.Nx - 1])    # Right side (N)
        
        # ==========================================
        # 4. Boundaries
        # ==========================================
        self.phi_left  = -self.VT * np.log(self.NA / self.ni)
        self.phi_right =  self.VT * np.log(self.ND / self.ni)

        self.p_left = self.NA
        self.p_right = (self.ni**2 / self.ND)

        self.n_left = (self.ni**2 / self.NA)
        self.n_right = self.ND

    # ==========================================
    # Bernoulli Function (Static Method)
    # ==========================================
    @staticmethod
    def B(x):
        tol = 1e-3
        y = np.zeros_like(x, dtype=float)
        
        small_idx = np.abs(x) < tol
        xs = x[small_idx]
        y[small_idx] = 1 - xs/2 + (xs**2)/12 - (xs**4)/720 + (xs**6)/30240
        
        xl = x[~small_idx]
        y[~small_idx] = xl / (np.exp(xl) - 1)
        return y

    def solve(self, Va_target=0.5, sweep_points=10):
        # استدعاء المتغيرات لتسهيل قراءة الكود (زي اللوجيك الأصلي)
        Nx, Ny, N_unk = self.Nx, self.Ny, self.N_unk
        dx, dy = self.dx, self.dy
        q, VT, eps_si, ni, tau = self.q, self.VT, self.eps_si, self.ni, self.tau
        C_net_col, Dn_vector_col, Dp_vector_col = self.C_net_col, self.Dn_vector_col, self.Dp_vector_col
        phi_left, phi_right = self.phi_left, self.phi_right
        p_left, p_right, n_left, n_right = self.p_left, self.p_right, self.n_left, self.n_right
        B = self.B
        
        # ==========================================
        # Equilibrium Initial Guess
        # ==========================================
        phi = np.zeros(N_unk)
        for k in range(N_unk):
            i = k % Nx
            phi[k] = phi_left + (phi_right - phi_left) * (i / (Nx - 1))

        print("Solving for Equilibrium...")
        for iter_idx in range(1, 201):
            n = ni * np.exp(phi / VT)
            p = ni * np.exp(-phi / VT)

            F_column = (q / eps_si) * (p - n + C_net_col)

            maindiag = (-2/dx**2 - 2/dy**2) * np.ones(N_unk)
            maindiag_F_Matrix = maindiag.copy()
            maindiag = maindiag - (q / (VT * eps_si)) * (p + n)
            
            offdiag_x = (1/dx**2) * np.ones(N_unk - 1)
            offdiag_y = (1/dy**2) * np.ones(N_unk - Nx)

            extra = np.arange(Nx - 1, Nx * (Ny - 1), Nx)
            offdiag_x[extra] = 0

            extra_R = np.concatenate((extra, [N_unk - 1]))
            extra_L = np.concatenate(([0], extra + 1))
            
            F_column[extra_R] += phi_right / dx**2
            F_column[extra_L] += phi_left / dx**2

            top_edge = np.arange(N_unk - Nx, N_unk)
            bottom_edge = np.arange(0, Nx)
            
            maindiag[bottom_edge] += 1/dy**2
            maindiag[top_edge] += 1/dy**2

            maindiag_F_Matrix[bottom_edge] += 1/dy**2
            maindiag_F_Matrix[top_edge] += 1/dy**2

            J = diags([maindiag, offdiag_x, offdiag_x, offdiag_y, offdiag_y], 
                      [0, 1, -1, Nx, -Nx], format='csr')
            
            F_Matrix = diags([maindiag_F_Matrix, offdiag_x, offdiag_x, offdiag_y, offdiag_y], 
                             [0, 1, -1, Nx, -Nx], format='csr')
            
            F = F_Matrix.dot(phi) + F_column

            dphi = -spsolve(J, F)
            maxStep = 0.05
            dphi = np.clip(dphi, -maxStep, maxStep)
            phi = phi + dphi

            max_dphi = np.max(np.abs(dphi))
            print(f"Eq Iter {iter_idx:2d}   {max_dphi:.3e}")

            if max_dphi < 1e-10:
                break

        phi_eq = phi.copy()
        n_eq = ni * np.exp(phi / VT)
        p_eq = ni * np.exp(-phi / VT)

        phi_old, n_old, p_old = phi_eq.copy(), n_eq.copy(), p_eq.copy()
        phi_new, n_new, p_new = phi_eq.copy(), n_eq.copy(), p_eq.copy()

        number_of_iterations = 0

        # ==========================================
        # DC Sweep & Gummel Iterations
        # ==========================================
        for dcsweep in range(1, sweep_points + 1):
            Va = Va_target * dcsweep / sweep_points
            phi_left_bias = phi_left + Va
            print(f"\n--- Starting Bias: {Va:.2f} V ---")
            
            for gummel in range(1, 201):
                number_of_iterations += 1

                # ------------------------------------
                # 1. Continuity Electrons
                # ------------------------------------
                psi_x = (phi_old[1:] - phi_old[:-1]) / VT
                Dn_x  = 0.5 * (Dn_vector_col[1:] + Dn_vector_col[:-1])
                alpha_x = q * Dn_x / (dx**2) 
                Bx_plus  = B(psi_x)
                Bx_minus = B(-psi_x)
                
                horizontal_fix = np.arange(Nx - 1, N_unk - Nx, Nx)
                alpha_x[horizontal_fix] = 0
                
                psi_y = (phi_old[Nx:] - phi_old[:-Nx]) / VT
                Dn_y  = 0.5 * (Dn_vector_col[Nx:] + Dn_vector_col[:-Nx])
                alpha_y = q * Dn_y / (dy**2)
                By_plus  = B(psi_y)
                By_minus = B(-psi_y)
                
                main_diag = np.zeros(N_unk)
                main_diag[:-1]  += (alpha_x * Bx_minus)
                main_diag[1:]   += (alpha_x * Bx_plus)
                main_diag[:-Nx] += (alpha_y * By_minus)
                main_diag[Nx:]  += (alpha_y * By_plus)

                v_right = -alpha_x * Bx_plus
                v_left  = -alpha_x * Bx_minus
                v_up    = -alpha_y * By_plus
                v_down  = -alpha_y * By_minus
                
                denom = tau * (n_old + ni) + tau * (p_old + ni)
                srh_diag = q * p_old / denom
                main_diag += srh_diag
                
                b = q * (ni**2) / denom
                
                right_edge = np.arange(Nx - 1, N_unk, Nx)
                left_edge = np.arange(0, N_unk, Nx)

                phi_top = phi_old[top_edge]
                phi_bottom = phi_old[bottom_edge]
                
                psi_y_top = (phi_top - phi_old[top_edge]) / VT
                psi_y_bottom = (phi_old[bottom_edge] - phi_bottom) / VT
                
                Dn_y_top = Dn_vector_col[top_edge]
                Dn_y_bottom = Dn_vector_col[bottom_edge]
                
                alpha_y_top = q * Dn_y_top / (dy**2)
                alpha_y_bottom = q * Dn_y_bottom / (dy**2)
                
                main_diag[top_edge] -= alpha_y_top * B(psi_y_top)
                main_diag[bottom_edge] -= alpha_y_bottom * B(-psi_y_bottom)
                main_diag[top_edge] += alpha_y_top * B(-psi_y_top)
                main_diag[bottom_edge] += alpha_y_bottom * B(psi_y_bottom)

                psi_x_right = (phi_right - phi_old[right_edge]) / VT
                psi_x_left =  (phi_old[left_edge] - phi_left_bias) / VT

                Dn_x_right = Dn_vector_col[right_edge]
                Dn_x_left = Dn_vector_col[left_edge]
                
                alpha_x_right = q * Dn_x_right / (dx**2)
                alpha_x_left = q * Dn_x_left / (dx**2)

                main_diag[right_edge] += alpha_x_right * B(-psi_x_right)
                main_diag[left_edge] += alpha_x_left * B(psi_x_left)
                
                b[right_edge] += alpha_x_right * n_right * B(psi_x_right)
                b[left_edge] += alpha_x_left * n_left * B(-psi_x_left)
                
                I_idx = np.concatenate([np.arange(N_unk), np.arange(N_unk-1), np.arange(1, N_unk), np.arange(N_unk-Nx), np.arange(Nx, N_unk)])
                J_idx = np.concatenate([np.arange(N_unk), np.arange(1, N_unk), np.arange(N_unk-1), np.arange(Nx, N_unk), np.arange(N_unk-Nx)])
                V_val = np.concatenate([main_diag, v_right, v_left, v_up, v_down])
                
                A_n = coo_matrix((V_val, (I_idx, J_idx)), shape=(N_unk, N_unk)).tocsr()
                n_new = spsolve(A_n, b)

                # ------------------------------------
                # 2. Continuity Holes
                # ------------------------------------
                psi_x = (phi_old[1:] - phi_old[:-1]) / VT 
                Dp_x  = 0.5 * (Dp_vector_col[1:] + Dp_vector_col[:-1])
                alpha_x = q * Dp_x / (dx**2) 
                Bx_plus  = B(psi_x)
                Bx_minus = B(-psi_x)
                alpha_x[horizontal_fix] = 0
                
                psi_y = (phi_old[Nx:] - phi_old[:-Nx]) / VT
                Dp_y  = 0.5 * (Dp_vector_col[Nx:] + Dp_vector_col[:-Nx])
                alpha_y = q * Dp_y / (dy**2)
                By_plus  = B(psi_y)
                By_minus = B(-psi_y)
                
                main_diag = np.zeros(N_unk)
                main_diag[:-1]  += (alpha_x * Bx_plus)
                main_diag[1:]   += (alpha_x * Bx_minus)
                main_diag[:-Nx] += (alpha_y * By_plus)
                main_diag[Nx:]  += (alpha_y * By_minus)
                
                v_right = -alpha_x * Bx_minus
                v_left  = -alpha_x * Bx_plus
                v_up    = -alpha_y * By_minus
                v_down  = -alpha_y * By_plus
                
                srh_diag = q * n_old / denom 
                main_diag += srh_diag
                
                b = q * (ni**2) / denom
                
                Dp_y_top = Dp_vector_col[top_edge]
                Dp_y_bottom = Dp_vector_col[bottom_edge]
                alpha_y_top = q * Dp_y_top / (dy**2)
                alpha_y_bottom = q * Dp_y_bottom / (dy**2)
                
                main_diag[top_edge] -= alpha_y_top * B(-psi_y_top)
                main_diag[bottom_edge] -= alpha_y_bottom * B(psi_y_bottom)
                main_diag[top_edge] += alpha_y_top * B(psi_y_top)
                main_diag[bottom_edge] += alpha_y_bottom * B(-psi_y_bottom)
                
                Dp_x_right = Dp_vector_col[right_edge]
                Dp_x_left = Dp_vector_col[left_edge]
                alpha_x_right = q * Dp_x_right / (dx**2)
                alpha_x_left = q * Dp_x_left / (dx**2)
                
                main_diag[right_edge] += alpha_x_right * B(psi_x_right)
                main_diag[left_edge] += alpha_x_left * B(-psi_x_left)
                
                b[right_edge] += alpha_x_right * p_right * B(-psi_x_right)
                b[left_edge] += alpha_x_left * p_left * B(psi_x_left)
                
                V_val_p = np.concatenate([main_diag, v_right, v_left, v_up, v_down])
                A_p = coo_matrix((V_val_p, (I_idx, J_idx)), shape=(N_unk, N_unk)).tocsr()
                p_new = spsolve(A_p, b)

                # ------------------------------------
                # 3. Poisson Equation Update
                # ------------------------------------
                F_column = (q / eps_si) * (p_new - n_new + C_net_col)
                
                maindiag = (-2/dx**2 - 2/dy**2) * np.ones(N_unk)
                maindiag_F = maindiag.copy()
                maindiag = maindiag - (q / (VT * eps_si)) * (p_new + n_new)
                
                offdiag_x = (1/dx**2) * np.ones(N_unk - 1)
                offdiag_y = (1/dy**2) * np.ones(N_unk - Nx)
                
                offdiag_x[extra] = 0
                
                F_column[extra_R] += phi_right / dx**2
                F_column[extra_L] += phi_left_bias / dx**2
                
                maindiag[bottom_edge] += 1/dy**2
                maindiag[top_edge] += 1/dy**2
                maindiag_F[bottom_edge] += 1/dy**2
                maindiag_F[top_edge] += 1/dy**2
                
                J_poisson = diags([maindiag, offdiag_x, offdiag_x, offdiag_y, offdiag_y], 
                                  [0, 1, -1, Nx, -Nx], format='csr')
                F_Matrix = diags([maindiag_F, offdiag_x, offdiag_x, offdiag_y, offdiag_y], 
                                 [0, 1, -1, Nx, -Nx], format='csr')
                
                F = F_Matrix.dot(phi_old) + F_column
                dphi = -spsolve(J_poisson, F)

                maxStep = 0.05 
                dphi = np.clip(dphi, -maxStep, maxStep)
                phi_new = phi_old + dphi

                n_new = np.maximum(n_new * np.exp(dphi / VT), 1e-10)
                p_new = np.maximum(p_new * np.exp(-dphi / VT), 1e-10)

                err_phi = np.max(np.abs(phi_new - phi_old))
                err_n = np.max(np.abs(n_new - n_old) / np.maximum(n_old, ni))
                err_p = np.max(np.abs(p_new - p_old) / np.maximum(p_old, ni))
                
                phi_old, n_old, p_old = phi_new.copy(), n_new.copy(), p_new.copy()
                
                print(f"Gummel: {gummel} | Err phi: {err_phi:.2e} | Err n: {err_n:.2e} | Err p: {err_p:.2e}")
                
                if err_phi < 1e-6 and err_n < 1e-5 and err_p < 1e-5:
                    break
        
        self.phi_new, self.n_new, self.p_new = phi_new, n_new, p_new
        return phi_new, n_new, p_new