# numerical_methods/newton_method.py
import numpy as np

def newton_method(f, x0, f_prime=None, tol=1e-6, max_iter=100):
    """
    Newton's method for finding roots of a function.
    
    Parameters:
    f: function - The function to find roots of
    x0: float - Initial guess
    f_prime: function - The derivative of f (if None, use numerical derivative)
    tol: float - Tolerance for convergence
    max_iter: int - Maximum number of iterations
    
    Returns:
    root: float - The estimated root
    iterations: int - Number of iterations performed
    history: list - History of x values
    """
    history = [x0]
    x = x0
    
    for i in range(max_iter):
        if f_prime is None:
            # Use numerical derivative if not provided
            h = 1e-6
            f_prime_x = (f(x + h) - f(x - h)) / (2 * h)
        else:
            f_prime_x = f_prime(x)
        
        if abs(f_prime_x) < 1e-10:
            raise ValueError("Derivative is too close to zero")
        
        x_new = x - f(x) / f_prime_x
        history.append(x_new)
        
        if abs(x_new - x) < tol:
            return x_new, i+1, history
        
        x = x_new
    
    raise ValueError("Newton's method did not converge")