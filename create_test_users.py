#!/usr/bin/env python3
"""
Script to create test users for development and testing purposes
"""
import os
import sys
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import app, db, User
import random

def create_test_users():
    """Create test users with various attributes"""
    
    with app.app_context():
        try:
            # Clear existing users (optional - comment out if you want to keep existing users)
            # User.query.delete()
            # db.session.commit()
            # print("Cleared existing users")
            
            # Test users data
            test_users = [
                {
                    'username': 'admin',
                    'email': 'admin@stockprediction.com',
                    'password': 'admin123',
                    'is_premium': True
                },
                {
                    'username': 'johndoe',
                    'email': 'john.doe@email.com',
                    'password': 'password123',
                    'is_premium': False
                },
                {
                    'username': 'janesmith',
                    'email': 'jane.smith@email.com',
                    'password': 'mypassword',
                    'is_premium': True
                },
                {
                    'username': 'testuser',
                    'email': 'test@test.com',
                    'password': 'test123',
                    'is_premium': False
                },
                {
                    'username': 'investor1',
                    'email': 'investor1@finance.com',
                    'password': 'invest2023',
                    'is_premium': True
                },
                {
                    'username': 'trader_bob',
                    'email': 'bob.trader@market.com',
                    'password': 'trading456',
                    'is_premium': False
                },
                {
                    'username': 'analyst_sara',
                    'email': 'sara.analyst@wall.st',
                    'password': 'analysis789',
                    'is_premium': True
                },
                {
                    'username': 'demo_user',
                    'email': 'demo@example.com',
                    'password': 'demo123',
                    'is_premium': False
                }
            ]
            
            created_users = []
            
            for user_data in test_users:
                # Check if user already exists
                existing_user = User.query.filter(
                    (User.username == user_data['username']) | 
                    (User.email == user_data['email'])
                ).first()
                
                if existing_user:
                    print(f"User {user_data['username']} already exists, skipping...")
                    continue
                
                # Create new user
                user = User(
                    username=user_data['username'],
                    email=user_data['email'],
                    is_premium=user_data['is_premium']
                )
                user.set_password(user_data['password'])
                
                # Set random creation dates (within last 30 days)
                days_ago = random.randint(0, 30)
                user.created_at = datetime.utcnow() - timedelta(days=days_ago)
                
                db.session.add(user)
                created_users.append(user_data)
            
            # Commit all changes
            db.session.commit()
            
            print(f"✅ Successfully created {len(created_users)} test users!")
            print("\n📋 User Credentials:")
            print("=" * 60)
            
            for user_data in created_users:
                status = "Premium" if user_data['is_premium'] else "Regular"
                print(f"Username: {user_data['username']:12} | Password: {user_data['password']:12} | Type: {status}")
            
            print("\n" + "=" * 60)
            print("🔑 You can now login with any of these credentials!")
            print("🔧 Access the admin panel at: http://127.0.0.1:5000/admin/users")
            print("💡 Default admin user: admin / admin123")
            
            # Display database statistics
            total_users = User.query.count()
            premium_users = User.query.filter_by(is_premium=True).count()
            recent_users = User.query.filter(
                User.created_at >= datetime.utcnow() - timedelta(days=7)
            ).count()
            
            print(f"\n📊 Database Statistics:")
            print(f"Total Users: {total_users}")
            print(f"Premium Users: {premium_users}")
            print(f"Recent Users (7 days): {recent_users}")
            
        except Exception as e:
            db.session.rollback()
            print(f"❌ Error creating test users: {str(e)}")
            return False
    
    return True

if __name__ == "__main__":
    print("🚀 Creating test users for Stock Prediction Platform...")
    print("=" * 60)
    
    success = create_test_users()
    
    if success:
        print("\n✨ Test users created successfully!")
        print("🌐 Start the Flask app and login with any of the credentials above.")
    else:
        print("\n❌ Failed to create test users. Check the error messages above.")