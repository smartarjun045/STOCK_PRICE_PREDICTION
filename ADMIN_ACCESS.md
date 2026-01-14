# Admin Panel Access Guide

## 🔧 Accessing the Admin Panel

The admin panel has been separated from the main dashboard for security purposes. To access the admin functionality:

### Direct URL Access
Navigate directly to: **`http://127.0.0.1:5000/admin/users`**

Or use the general admin route: **`http://127.0.0.1:5000/admin`**

### 👤 Test User Credentials

Use any of these test accounts to login and access the admin panel:

| Username     | Password     | Type    | Purpose |
|--------------|--------------|---------|---------|
| `admin`      | `admin123`   | Premium | Main admin account |
| `johndoe`    | `password123`| Regular | Standard user |
| `janesmith`  | `mypassword` | Premium | Premium user |
| `testuser`   | `test123`    | Regular | Test account |
| `investor1`  | `invest2023` | Premium | Investor account |
| `trader_bob` | `trading456` | Regular | Trader account |
| `analyst_sara`| `analysis789`| Premium | Analyst account |
| `demo_user`  | `demo123`    | Regular | Demo account |

## 🛡️ Security Features

### Current Setup (Development Mode)
- Any logged-in user can access the admin panel
- Password hashes are displayed (for development/testing)
- Full CRUD operations available

### Production Recommendations
- Add `is_admin` field to User model
- Implement role-based access control
- Hide sensitive information from non-admin users
- Add audit logging for admin actions
- Implement proper authentication middleware

## 🔍 Admin Panel Features

### User Management
- **View All Users**: Complete list with credentials
- **Search Functionality**: Filter by username or email
- **User Statistics**: Total, premium, and recent user counts
- **Password Visibility**: Toggle to show/hide password hashes
- **Account Management**: Delete users, toggle premium status

### Actions Available
1. **Edit User**: Modify user information (placeholder)
2. **Delete User**: Remove user account (with safety checks)
3. **Toggle Premium**: Grant/revoke premium access
4. **View Details**: Full user information display

## 🚀 Usage Instructions

1. **Start the Flask App**:
   ```bash
   python app.py
   ```

2. **Login to the System**:
   - Visit: `http://127.0.0.1:5000`
   - Use any test credentials above

3. **Access Admin Panel**:
   - Navigate to: `http://127.0.0.1:5000/admin/users`
   - Or type the URL directly in the browser

4. **Manage Users**:
   - View all registered users and their details
   - Use search to find specific users
   - Perform administrative actions as needed

## ⚠️ Important Notes

- **Development Only**: This setup is for development and testing
- **Security Warning**: Password hashes are visible in dev mode
- **Database**: Uses SQLite database (`instance/app.db`)
- **Backup**: Consider backing up the database before making changes

## 🔄 Creating More Test Users

To add more test users, run:
```bash
python create_test_users.py
```

This script will create additional users without duplicating existing ones.

## 🔒 Enhanced Security (Optional)

To add proper admin role checking, update the User model:

```python
# Add to User model in app.py
is_admin = db.Column(db.Boolean, default=False)

# Update admin routes to check permissions
if not current_user.is_admin:
    flash('Admin privileges required', 'error')
    return redirect(url_for('dashboard'))
```

---

**Happy testing! 🎉**