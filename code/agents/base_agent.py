from abc import ABC, abstractmethod

class BaseAgent(ABC):

    @abstractmethod
    def select_action(self, state):
        raise NotImplementedError

    @abstractmethod
    def store_transition(self, state, action, next_state, reward, done):
        raise NotImplementedError

    @abstractmethod
    def update(self):
        raise NotImplementedError
    
    @abstractmethod
    def save(self, filename):
        raise NotImplementedError
    
    @abstractmethod
    def load(self, filename):
        raise NotImplementedError